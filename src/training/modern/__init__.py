"""Data pipeline and trainer for the modern (Phase 8+) training stack."""

from .data import (
    BOS,
    EOS,
    IGNORE_INDEX,
    PAD,
    RecordStore,
    TokenBudgetBatcher,
    TrainingRecord,
    build_record_stores,
)
from .trainer import JsonlLogger, ModernTrainer, TrainingConfig, cosine_schedule

__all__ = [
    "BOS",
    "EOS",
    "IGNORE_INDEX",
    "JsonlLogger",
    "ModernTrainer",
    "PAD",
    "RecordStore",
    "TokenBudgetBatcher",
    "TrainingConfig",
    "TrainingRecord",
    "build_record_stores",
    "cosine_schedule",
]
