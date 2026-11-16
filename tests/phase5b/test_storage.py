from __future__ import annotations

import pytest

from src.training.storage import estimate_coding_storage


def test_coding_storage_estimate_is_explicit_and_additive() -> None:
    estimate = estimate_coding_storage(
        scenario="test",
        raw_dataset_bytes=1_000,
        checkpoint_bytes=100,
        checkpoint_count=2,
        logs_bytes=50,
    )
    assert estimate.total_bytes == sum(
        (
            estimate.raw_dataset_bytes,
            estimate.processed_dataset_bytes,
            estimate.tokenized_shard_bytes,
            estimate.validation_bytes,
            estimate.test_bytes,
            estimate.checkpoint_bytes,
            estimate.logs_bytes,
            estimate.temporary_bytes,
        )
    )
    assert estimate.assumptions["measurement_type"] == "analytical_estimate"


def test_coding_storage_estimate_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        estimate_coding_storage(scenario="bad", raw_dataset_bytes=-1, checkpoint_bytes=1)
