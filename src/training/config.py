"""Explicit Phase 4 training configuration and device selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Phase4TrainingConfig:
    epochs: int = 1
    batch_size: int = 2
    gradient_accumulation_steps: int = 1
    learning_rate: float = 3e-3
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seed: int = 1337
    device: str = "cpu"
    checkpoint_interval_steps: int = 1
    keep_last_checkpoints: int = 3
    scheduler: str = "linear"
    warmup_steps: int = 0
    terminal_logging: bool = True

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.checkpoint_interval_steps < 1:
            raise ValueError("checkpoint_interval_steps must be positive")
        if self.keep_last_checkpoints < 1:
            raise ValueError("keep_last_checkpoints must be at least one")
        if self.scheduler not in {"none", "linear"}:
            raise ValueError("scheduler must be none or linear")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.device != "auto" and self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be auto, cpu, or cuda[:index]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but PyTorch reports CUDA unavailable")
    return device
