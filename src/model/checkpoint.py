"""Compatibility-checked reference-model checkpoints."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.tokenizer import NyxoTokenizer

from .transformer import DecoderOnlyTransformer


def tokenizer_artifact_id(tokenizer: NyxoTokenizer) -> str:
    payload = {
        "config": tokenizer.config.to_dict(),
        "backend": tokenizer.backend.to_str(),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def checkpoint_metadata(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    *,
    step: int,
    seed: int | None,
) -> dict[str, Any]:
    return {
        "checkpoint_schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "framework_version": torch.__version__,
        "model_parameter_count": model.parameter_count(),
        "model_trainable_parameter_count": model.parameter_count(trainable_only=True),
        "model_config": model.config.to_dict(),
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "training_step": step,
        "random_seed": seed,
    }


def save_checkpoint(
    path: str | Path,
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    step: int = 0,
    seed: int | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = checkpoint_metadata(model, tokenizer, step=step, seed=seed)
    if extra_metadata:
        metadata["extra"] = extra_metadata
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "metadata": metadata,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, destination)
    return destination


def load_checkpoint(
    path: str | Path,
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing metadata")
    if metadata.get("tokenizer_version") != tokenizer.config.version:
        raise ValueError("Checkpoint tokenizer version does not match the loaded tokenizer")
    if metadata.get("tokenizer_artifact_id") != tokenizer_artifact_id(tokenizer):
        raise ValueError("Checkpoint tokenizer artifact does not match the loaded tokenizer")
    if metadata.get("tokenizer_vocab_size") != tokenizer.vocab_size:
        raise ValueError("Checkpoint vocabulary size does not match the loaded tokenizer")
    if model.config.to_dict() != metadata.get("model_config"):
        raise ValueError("Checkpoint model configuration does not match the target model")
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None:
        if "optimizer_state_dict" not in payload:
            raise ValueError("Checkpoint has no optimizer state for the requested optimizer")
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return metadata
