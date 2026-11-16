"""Atomic, compatibility-checked Phase 4 training checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.model import DecoderOnlyTransformer
from src.model.checkpoint import tokenizer_artifact_id
from src.tokenizer import NyxoTokenizer


class CheckpointIntegrityError(ValueError):
    """Raised when a checkpoint is incomplete or its sidecar hash differs."""


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot be used for the requested run."""


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np

        state["numpy"] = np.random.get_state()
    except ImportError:
        state["numpy"] = None
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if state.get("numpy") is not None:
        try:
            import numpy as np

            np.random.set_state(state["numpy"])
        except ImportError:
            pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


class TrainingCheckpointManager:
    """Write unique checkpoint files and retain the configured recent set."""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        keep_last: int = 3,
        protected_paths: tuple[str | Path, ...] = (),
    ) -> None:
        if keep_last < 1:
            raise ValueError("keep_last must be at least one")
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last
        self.protected_paths = {Path(path).resolve() for path in protected_paths}

    def _new_path(self, step: int) -> Path:
        base = self.run_dir / f"checkpoint_step_{step:08d}.pt"
        candidate = base
        suffix = 1
        while candidate.exists():
            candidate = self.run_dir / f"checkpoint_step_{step:08d}_r{suffix}.pt"
            suffix += 1
        if candidate.resolve() in self.protected_paths:
            raise CheckpointIntegrityError(f"Refusing to write protected checkpoint: {candidate}")
        return candidate

    def save(
        self,
        *,
        model: DecoderOnlyTransformer,
        tokenizer: NyxoTokenizer,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        state: dict[str, Any],
        training_config: dict[str, Any],
        manifest_metadata: dict[str, Any],
        preprocessing_version: str,
        split_id: str,
        run_id: str,
    ) -> Path:
        destination = self._new_path(int(state["global_step"]))
        metadata = {
            "checkpoint_schema_version": 1,
            "checkpoint_type": "phase4_training",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "framework_version": torch.__version__,
            "run_id": run_id,
            "model_config": model.config.to_dict(),
            "model_parameter_count": model.parameter_count(),
            "tokenizer_version": tokenizer.config.version,
            "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "manifest": manifest_metadata,
            "preprocessing_version": preprocessing_version,
            "split_id": split_id,
            "training_config": training_config,
            "state": state,
        }
        payload = {
            "metadata": metadata,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "rng_state": capture_rng_state(),
        }
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=destination.parent, delete=False) as handle:
                temporary_path = Path(handle.name)
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
            digest = _sha256(destination)
            _atomic_text(
                destination.with_suffix(destination.suffix + ".sha256"),
                f"{digest}  {destination.name}\n",
            )
            self._prune()
            return destination
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()

    def _checkpoint_paths(self) -> list[Path]:
        return sorted(self.run_dir.glob("checkpoint_step_*.pt"), key=lambda path: path.stat().st_mtime)

    def _prune(self) -> None:
        paths = self._checkpoint_paths()
        for path in paths[:-self.keep_last]:
            if path.resolve() in self.protected_paths:
                continue
            sidecar = path.with_suffix(path.suffix + ".sha256")
            path.unlink(missing_ok=True)
            sidecar.unlink(missing_ok=True)

    def latest(self) -> Path | None:
        paths = self._checkpoint_paths()
        return paths[-1] if paths else None

    def verify_integrity(self, path: str | Path) -> None:
        checkpoint = Path(path)
        if not checkpoint.is_file():
            raise CheckpointIntegrityError(f"Checkpoint does not exist: {checkpoint}")
        sidecar = checkpoint.with_suffix(checkpoint.suffix + ".sha256")
        if not sidecar.is_file():
            raise CheckpointIntegrityError(f"Checkpoint hash sidecar is missing: {sidecar}")
        expected = sidecar.read_text(encoding="utf-8").split()[0]
        actual = _sha256(checkpoint)
        if expected != actual:
            raise CheckpointIntegrityError(f"Checkpoint hash mismatch: {checkpoint}")
        try:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Checkpoint cannot be loaded: {checkpoint}") from exc
        required = {
            "metadata",
            "model_state_dict",
            "optimizer_state_dict",
            "scheduler_state_dict",
            "rng_state",
        }
        if not required.issubset(payload):
            raise CheckpointIntegrityError("Checkpoint is missing required training state")

    def load(
        self,
        path: str | Path,
        *,
        model: DecoderOnlyTransformer,
        tokenizer: NyxoTokenizer,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        expected_manifest: dict[str, Any],
        expected_preprocessing_version: str,
        expected_split_id: str,
        expected_training_config: dict[str, Any],
    ) -> dict[str, Any]:
        checkpoint = Path(path)
        self.verify_integrity(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata = payload["metadata"]
        if metadata.get("checkpoint_type") != "phase4_training":
            raise CheckpointCompatibilityError("Checkpoint is not a Phase 4 training checkpoint")
        checks = {
            "model configuration": metadata.get("model_config") == model.config.to_dict(),
            "tokenizer version": metadata.get("tokenizer_version") == tokenizer.config.version,
            "tokenizer artifact": metadata.get("tokenizer_artifact_id") == tokenizer_artifact_id(tokenizer),
            "tokenizer vocabulary": metadata.get("tokenizer_vocab_size") == tokenizer.vocab_size,
            "manifest": metadata.get("manifest") == expected_manifest,
            "preprocessing version": metadata.get("preprocessing_version") == expected_preprocessing_version,
            "split": metadata.get("split_id") == expected_split_id,
            "training configuration": metadata.get("training_config") == expected_training_config,
        }
        failures = [name for name, passed in checks.items() if not passed]
        if failures:
            raise CheckpointCompatibilityError(
                "Checkpoint compatibility validation failed: " + ", ".join(failures)
            )
        model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None:
            if payload["scheduler_state_dict"] is None:
                raise CheckpointCompatibilityError("Checkpoint has no scheduler state")
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        restore_rng_state(payload["rng_state"])
        return metadata["state"]
