"""Checkpoint format for the modern model.

The Phase-7 checkpoint format stores fp32 weights plus fp32 Adam state, at
12 bytes per parameter. For a 300M model that is 3.6 GB per save, which
does not fit on this machine's disk while keeping a resume point.

This module therefore separates the two concerns:

* **weights** are stored in bf16, which halves the size and matches the
  dtype the model actually trains in;
* **optimizer state** is stored in a separate file, so a checkpoint can be
  kept for evaluation while the resumable state is kept separately, and
  stored shards can be written one at a time instead of one large buffer.

Loading a bf16 checkpoint into an fp32 model upcasts automatically, so the
saved format does not constrain the training precision.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config import ModernModelConfig
from .transformer import ModernDecoderOnlyTransformer


@dataclass
class ModernCheckpointMetadata:
    model_config: dict[str, Any]
    training_step: int
    tokens_seen: int
    validation_loss: float | None
    created_at: str
    extra: dict[str, Any]

    @classmethod
    def build(
        cls,
        config: ModernModelConfig,
        training_step: int,
        tokens_seen: int,
        validation_loss: float | None,
        extra: dict[str, Any] | None = None,
    ) -> "ModernCheckpointMetadata":
        return cls(
            model_config=config.to_dict(),
            training_step=training_step,
            tokens_seen=tokens_seen,
            validation_loss=validation_loss,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            extra=extra or {},
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save(payload: Any, destination: Path) -> None:
    """Write a torch payload so that the file is either complete or absent.

    A machine that reboots in the middle of a write leaves a truncated file
    behind. The supervisor picks the newest checkpoint that has an optimiser
    file next to it as the resume point, so a torn file would be selected,
    would fail to load, and would cost the whole run. Writing to a temporary
    file in the same directory and renaming it into place makes the
    checkpoint appear atomically: ``os.replace`` is atomic within a
    filesystem.
    """

    temporary = destination.with_name(destination.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def save_modern_checkpoint(
    path: str | Path,
    model: ModernDecoderOnlyTransformer,
    metadata: ModernCheckpointMetadata,
    optimizer: torch.optim.Optimizer | None = None,
    weight_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Write weights (bf16 by default) and, optionally, optimizer state."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    state = {key: value.detach().to(weight_dtype).cpu() for key, value in model.state_dict().items()}
    payload = {
        "format": "nyxo-modern-checkpoint",
        "format_version": 1,
        "metadata": asdict(metadata),
        "weights": state,
    }
    _atomic_save(payload, destination)

    if optimizer is not None:
        optimizer_path = destination.with_name(destination.stem + "_optimizer.pt")
        _atomic_save(
            {
                "format": "nyxo-modern-optimizer",
                "format_version": 1,
                "optimizer": optimizer.state_dict(),
                "metadata": asdict(metadata),
            },
            optimizer_path,
        )
    return destination


def load_modern_checkpoint(
    path: str | Path,
    model: ModernDecoderOnlyTransformer | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str = "cpu",
    allow_missing_optimizer: bool = True,
) -> ModernCheckpointMetadata:
    """Restore a checkpoint into a model and/or optimizer.

    When ``allow_missing_optimizer`` is set (the default) a missing optimiser
    file is not an error: the weights are still restored and the optimiser
    keeps its initial state. That turns a lost optimiser file into a reset
    of the Adam moments instead of the loss of the run. The step counter and
    the token count are taken from the checkpoint either way, so the run
    continues from where it stopped.
    """

    source = Path(path)
    payload = torch.load(source, map_location=map_location, weights_only=False)
    metadata = ModernCheckpointMetadata(**payload["metadata"])
    if model is not None:
        state = {key: value.to(torch.float32) for key, value in payload["weights"].items()}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise ValueError(f"checkpoint is missing parameters: {sorted(missing)[:8]}")
        if unexpected:
            raise ValueError(f"checkpoint contains unknown parameters: {sorted(unexpected)[:8]}")
    if optimizer is not None:
        optimizer_path = source.with_name(source.stem + "_optimizer.pt")
        if optimizer_path.exists():
            optimizer_payload = torch.load(optimizer_path, map_location=map_location, weights_only=False)
            optimizer.load_state_dict(optimizer_payload["optimizer"])
        elif not allow_missing_optimizer:
            raise FileNotFoundError(f"optimizer state not found next to checkpoint: {optimizer_path}")
    return metadata


def checkpoint_digest(path: str | Path) -> str:
    """SHA-256 of a checkpoint file, for provenance records."""

    return _sha256(Path(path))


def write_run_metadata(run_dir: str | Path, payload: dict[str, Any]) -> Path:
    """Write the sidecar JSON that accompanies every run directory."""

    destination = Path(run_dir) / "run_metadata.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return destination
