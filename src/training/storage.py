"""Non-destructive storage measurements for Phase 4 runs."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def path_size(path: str | Path) -> int:
    target = Path(path)
    if not target.exists():
        return 0
    if target.is_file():
        return target.stat().st_size
    return sum(item.stat().st_size for item in target.rglob("*") if item.is_file())


@dataclass(frozen=True)
class StorageReport:
    generated_at_utc: str
    raw_path: str
    processed_path: str
    checkpoint_path: str
    cache_path: str
    raw_bytes: int
    processed_bytes: int
    checkpoint_bytes: int
    cache_bytes: int
    free_bytes_on_raw_volume: int | None
    free_bytes_on_checkpoint_volume: int | None
    estimated_processed_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination


@dataclass(frozen=True)
class CodingStorageEstimate:
    """Scenario estimate for future coding-data artifacts.

    Values are estimates derived from an assumed raw corpus size; this class
    deliberately does not create or download any data.
    """

    scenario: str
    raw_dataset_bytes: int
    processed_dataset_bytes: int
    tokenized_shard_bytes: int
    validation_bytes: int
    test_bytes: int
    checkpoint_bytes: int
    logs_bytes: int
    temporary_bytes: int
    total_bytes: int
    assumptions: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate_coding_storage(
    *,
    scenario: str,
    raw_dataset_bytes: int,
    checkpoint_bytes: int,
    checkpoint_count: int = 8,
    processed_multiplier: float = 1.25,
    tokenized_multiplier: float = 1.50,
    validation_fraction: float = 0.05,
    test_fraction: float = 0.05,
    logs_bytes: int = 512 * 1024 * 1024,
    temporary_multiplier: float = 0.50,
) -> CodingStorageEstimate:
    """Estimate future storage without touching the filesystem."""

    if raw_dataset_bytes < 0 or checkpoint_bytes < 0 or checkpoint_count < 0:
        raise ValueError("storage sizes and checkpoint count must be non-negative")
    if processed_multiplier < 0 or tokenized_multiplier < 0 or temporary_multiplier < 0:
        raise ValueError("storage multipliers must be non-negative")
    if not 0.0 <= validation_fraction <= 1.0 or not 0.0 <= test_fraction <= 1.0:
        raise ValueError("validation/test fractions must be in [0, 1]")
    processed = int(raw_dataset_bytes * processed_multiplier)
    tokenized = int(raw_dataset_bytes * tokenized_multiplier)
    validation = int(tokenized * validation_fraction)
    test = int(tokenized * test_fraction)
    checkpoints = checkpoint_bytes * checkpoint_count
    temporary = int((raw_dataset_bytes + processed + tokenized) * temporary_multiplier)
    total = raw_dataset_bytes + processed + tokenized + validation + test + checkpoints + logs_bytes + temporary
    return CodingStorageEstimate(
        scenario=scenario,
        raw_dataset_bytes=raw_dataset_bytes,
        processed_dataset_bytes=processed,
        tokenized_shard_bytes=tokenized,
        validation_bytes=validation,
        test_bytes=test,
        checkpoint_bytes=checkpoints,
        logs_bytes=logs_bytes,
        temporary_bytes=temporary,
        total_bytes=total,
        assumptions={
            "processed_multiplier": processed_multiplier,
            "tokenized_multiplier": tokenized_multiplier,
            "validation_fraction_of_tokenized": validation_fraction,
            "test_fraction_of_tokenized": test_fraction,
            "checkpoint_count": checkpoint_count,
            "temporary_multiplier_of_raw_processed_tokenized": temporary_multiplier,
            "measurement_type": "analytical_estimate",
        },
    )


def estimate_processed_size(raw_path: str | Path, accepted_records: int, total_records: int) -> int | None:
    if total_records <= 0 or accepted_records < 0:
        return None
    raw_bytes = path_size(raw_path)
    if raw_bytes == 0:
        return 0
    return int(raw_bytes * (accepted_records / total_records) * 1.25)


def _free_bytes(path: Path) -> int | None:
    try:
        return shutil.disk_usage(path.resolve()).free
    except OSError:
        return None


def build_storage_report(
    *,
    raw_path: str | Path,
    processed_path: str | Path,
    checkpoint_path: str | Path,
    cache_path: str | Path,
    generated_at_utc: str,
    estimated_processed_bytes: int | None = None,
) -> StorageReport:
    raw = Path(raw_path)
    processed = Path(processed_path)
    checkpoints = Path(checkpoint_path)
    cache = Path(cache_path)
    return StorageReport(
        generated_at_utc=generated_at_utc,
        raw_path=str(raw),
        processed_path=str(processed),
        checkpoint_path=str(checkpoints),
        cache_path=str(cache),
        raw_bytes=path_size(raw),
        processed_bytes=path_size(processed),
        checkpoint_bytes=path_size(checkpoints),
        cache_bytes=path_size(cache),
        free_bytes_on_raw_volume=_free_bytes(raw.parent if raw.parent.exists() else Path.cwd()),
        free_bytes_on_checkpoint_volume=_free_bytes(
            checkpoints.parent if checkpoints.parent.exists() else Path.cwd()
        ),
        estimated_processed_bytes=estimated_processed_bytes,
    )
