"""Audit tests for deterministic, leakage-safe train/validation/test splitting."""

from __future__ import annotations

import hashlib

import pytest

from src.training.data import (
    DeduplicationConfig,
    PreparedSample,
    SplitConfig,
    expected_split_counts,
    split_samples,
)
from src.training.data.deduplication import deduplicate_samples

CATEGORIES = ("code_pretraining", "documentation", "testing_debugging", "software_engineering")


def _sample(
    index: int,
    *,
    source: str = "source-a",
    category: str = "code_pretraining",
    text: str | None = None,
) -> PreparedSample:
    content = text or (
        f"record-{index:05d}-"
        + hashlib.sha256(f"unique-{index}".encode()).hexdigest()
        + hashlib.sha256(f"tail-{index}".encode()).hexdigest()
    )
    return PreparedSample(
        sample_id=f"sample-{index:05d}",
        source_id=source,
        text=content,
        content_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        metadata={"task_category": category, "programming_language": "python"},
        preprocessing_version="split-audit",
    )


def _split(samples, config: SplitConfig, *, near_pairs=None):
    deduplication = deduplicate_samples(
        samples,
        DeduplicationConfig(near_duplicate_threshold=0.9),
        near_duplicate_pairs=[] if near_pairs is None else near_pairs,
    )
    return split_samples(
        samples,
        manifest_id="manifest-split-audit",
        dataset_version="dataset-split-audit",
        config=config,
        deduplication=deduplication,
    )


@pytest.mark.parametrize(
    ("total", "expected"),
    [
        (10, {"train": 8, "validation": 1, "test": 1}),
        (100, {"train": 80, "validation": 10, "test": 10}),
        (1050, {"train": 840, "validation": 105, "test": 105}),
        (1051, {"train": 841, "validation": 105, "test": 105}),
        (13, {"train": 11, "validation": 1, "test": 1}),
        (97, {"train": 77, "validation": 10, "test": 10}),
    ],
)
def test_expected_counts_are_largest_remainder(total, expected) -> None:
    counts = expected_split_counts(total, SplitConfig())
    assert counts == expected
    assert sum(counts.values()) == total


@pytest.mark.parametrize("total", [10, 100, 1050, 1051, 13, 97])
def test_every_record_is_assigned_exactly_once_and_counts_are_exact(total) -> None:
    samples = [
        _sample(
            index,
            source=f"source-{index % 5}",
            category=CATEGORIES[index % len(CATEGORIES)],
        )
        for index in range(total)
    ]
    config = SplitConfig(seed=1337)
    assignment = _split(samples, config)
    assert assignment.counts == expected_split_counts(total, config)
    assert len(assignment.sample_to_split) == total
    assert set(assignment.sample_to_split) == {sample.sample_id for sample in samples}
    assert set(assignment.sample_to_split.values()) <= {"train", "validation", "test"}
    assert assignment.provenance["targets"] == assignment.counts


def test_split_is_deterministic_for_the_same_seed() -> None:
    samples = [_sample(index) for index in range(100)]
    config = SplitConfig(seed=1337)
    first = _split(samples, config)
    second = _split(samples, config)
    assert first.split_id == second.split_id
    assert first.sample_to_split == second.sample_to_split
    assert first.counts == second.counts


def test_exact_and_near_duplicates_never_cross_splits() -> None:
    samples = [_sample(index) for index in range(40)]
    identical = _sample(40, text=samples[0].text)
    near = _sample(41, text=samples[1].text + "\n# copied line")
    samples.extend([identical, near])
    deduplication = deduplicate_samples(
        samples,
        DeduplicationConfig(near_duplicate_threshold=0.9),
        near_duplicate_pairs=[(samples[1].sample_id, near.sample_id, 0.95)],
    )
    assignment = split_samples(
        samples,
        manifest_id="manifest-split-audit",
        dataset_version="dataset-split-audit",
        config=SplitConfig(seed=9),
        deduplication=deduplication,
    )
    for group_id in set(deduplication.sample_to_group.values()):
        members = [
            sample_id
            for sample_id, group in deduplication.sample_to_group.items()
            if group == group_id
        ]
        assert len({assignment.sample_to_split[member] for member in members}) == 1
    assert assignment.sample_to_split[samples[0].sample_id] == assignment.sample_to_split[
        identical.sample_id
    ]
    assert assignment.sample_to_split[samples[1].sample_id] == assignment.sample_to_split[
        near.sample_id
    ]


def test_source_grouping_falls_back_when_exact_quotas_are_unreachable() -> None:
    sizes = [702, 266, 26, 25, 24, 7]
    samples = []
    index = 0
    for source_index, size in enumerate(sizes):
        for _ in range(size):
            samples.append(_sample(index, source=f"source-{source_index}"))
            index += 1
    config = SplitConfig(seed=1337, prevent_source_leakage=True)
    assignment = _split(samples, config)
    assert sum(sizes) == 1050
    assert assignment.counts == {"train": 840, "validation": 105, "test": 105}
    assert assignment.provenance["mode"] == "dedup_group"
    assert assignment.provenance["source_leakage_requested"] is True
    assert assignment.provenance["source_leakage_applied"] is False
    assert any("fell back" in note for note in assignment.notes)
    # Provenance is retained per source even though sources span splits.
    assert len(assignment.provenance["sources"]) == len(sizes)
    for counts in assignment.provenance["sources"].values():
        assert sum(counts.values()) > 0


def test_source_grouping_is_applied_when_a_source_partition_exists() -> None:
    sizes = [80, 10, 10]
    samples = []
    index = 0
    for source_index, size in enumerate(sizes):
        for _ in range(size):
            samples.append(_sample(index, source=f"source-{source_index}"))
            index += 1
    config = SplitConfig(seed=1337, prevent_source_leakage=True)
    assignment = _split(samples, config)
    assert assignment.counts == {"train": 80, "validation": 10, "test": 10}
    assert assignment.provenance["mode"] == "source"
    assert assignment.provenance["source_leakage_applied"] is True
    for source_index in range(len(sizes)):
        splits = {
            assignment.sample_to_split[sample.sample_id]
            for sample in samples
            if sample.source_id == f"source-{source_index}"
        }
        assert len(splits) == 1


def test_category_provenance_is_proportional_to_the_configured_ratios() -> None:
    category_sizes = {
        "code_pretraining": 522,
        "testing_debugging": 389,
        "documentation": 92,
        "software_engineering": 47,
    }
    samples = []
    index = 0
    for category, size in category_sizes.items():
        for _ in range(size):
            samples.append(_sample(index, category=category))
            index += 1
    assignment = _split(samples, SplitConfig(seed=1337))
    assert assignment.counts == {"train": 840, "validation": 105, "test": 105}
    for category, size in category_sizes.items():
        counts = assignment.provenance["categories"][category]
        assert sum(counts.values()) == size
        train_share = counts["train"] / size
        assert 0.75 <= train_share <= 0.85, (category, counts)


def test_split_assignment_roundtrip_rejects_inconsistent_counts(tmp_path) -> None:
    samples = [_sample(index) for index in range(10)]
    assignment = _split(samples, SplitConfig())
    path = assignment.save_immutable(tmp_path / "split_assignment.json")
    reloaded = type(assignment).load(path)
    assert reloaded.sample_to_split == assignment.sample_to_split
    assert reloaded.provenance == assignment.provenance

    payload = assignment.to_dict()
    payload["counts"] = {"train": 9, "validation": 1, "test": 0}
    broken = type(assignment).from_dict(payload)
    with pytest.raises(ValueError, match="does not match"):
        broken.validate()


def test_different_seeds_produce_reproducible_but_distinct_membership() -> None:
    samples = [_sample(index) for index in range(100)]
    first = _split(samples, SplitConfig(seed=1337))
    second = _split(samples, SplitConfig(seed=1337))
    other = _split(samples, SplitConfig(seed=7))
    assert first.sample_to_split == second.sample_to_split
    assert first.counts == other.counts == {"train": 80, "validation": 10, "test": 10}
    assert first.sample_to_split != other.sample_to_split
    assert other.sample_to_split == _split(samples, SplitConfig(seed=7)).sample_to_split


def test_strict_source_isolation_keeps_every_repository_whole() -> None:
    sizes = [702, 266, 26, 25, 24, 7]
    samples = []
    index = 0
    for source_index, size in enumerate(sizes):
        for _ in range(size):
            samples.append(_sample(index, source=f"repo-{source_index}"))
            index += 1
    config = SplitConfig(
        seed=1337,
        prevent_source_leakage=True,
        require_source_isolation=True,
    )
    assignment = _split(samples, config)
    assert assignment.provenance["mode"] == "source_isolated"
    assert assignment.provenance["source_isolation_required"] is True
    assert assignment.provenance["source_leakage_applied"] is True
    assert sum(assignment.counts.values()) == sum(sizes)
    assert all(assignment.counts[name] > 0 for name in ("train", "validation", "test"))
    for source_index in range(len(sizes)):
        splits = {
            assignment.sample_to_split[sample.sample_id]
            for sample in samples
            if sample.source_id == f"repo-{source_index}"
        }
        assert len(splits) == 1
    assert any("whole repositories are atomic" in note for note in assignment.notes)


def test_strict_source_isolation_uses_exact_partition_when_available() -> None:
    sizes = [80, 10, 10]
    samples = []
    index = 0
    for source_index, size in enumerate(sizes):
        for _ in range(size):
            samples.append(_sample(index, source=f"repo-{source_index}"))
            index += 1
    config = SplitConfig(
        seed=1337,
        prevent_source_leakage=True,
        require_source_isolation=True,
    )
    assignment = _split(samples, config)
    assert assignment.provenance["mode"] == "source"
    assert assignment.counts == {"train": 80, "validation": 10, "test": 10}
    assert not any("whole repositories are atomic" in note for note in assignment.notes)


def test_strict_source_isolation_is_deterministic() -> None:
    sizes = [61, 23, 11, 7, 3, 2]
    samples = []
    index = 0
    for source_index, size in enumerate(sizes):
        for _ in range(size):
            samples.append(_sample(index, source=f"repo-{source_index}"))
            index += 1
    config = SplitConfig(
        seed=99,
        prevent_source_leakage=True,
        require_source_isolation=True,
    )
    first = _split(samples, config)
    second = _split(samples, config)
    assert first.sample_to_split == second.sample_to_split
    assert first.split_id == second.split_id


def test_require_source_isolation_requires_leakage_prevention() -> None:
    with pytest.raises(ValueError, match="requires prevent_source_leakage"):
        SplitConfig(prevent_source_leakage=False, require_source_isolation=True)


def test_strict_source_isolation_needs_one_source_per_split() -> None:
    samples = [_sample(index, source="only-source") for index in range(10)]
    config = SplitConfig(
        seed=1337,
        prevent_source_leakage=True,
        require_source_isolation=True,
    )
    with pytest.raises(ValueError, match="at least one whole source"):
        _split(samples, config)
