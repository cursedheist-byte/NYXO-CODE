from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.training.data.deduplication import DeduplicationConfig, deduplicate_samples
from src.training.data.manifest import (
    DatasetManifest,
    LicenseRecord,
    ManifestValidationError,
    SourceRecord,
    file_sha256,
)
from src.training.data.preprocessing import (
    PreparedSample,
    PreprocessingConfig,
    PreprocessingError,
    preprocess_jsonl,
)
from src.training.data.splitting import SplitConfig, split_samples
from src.training.data.streaming import iter_prepared_samples, iter_split_samples, iter_token_batches


def _sample(sample_id: str, text: str, source_id: str = "source-a") -> PreparedSample:
    return PreparedSample(
        sample_id=sample_id,
        source_id=source_id,
        text=text,
        content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        metadata={"programming_language": "python", "language": "en"},
        preprocessing_version="test-preprocess",
    )


def test_manifest_validates_and_rejects_unreviewed_license(phase4_manifest) -> None:
    phase4_manifest.validate(require_approved=True)
    pending = replace(
        phase4_manifest,
        license_records=(replace(phase4_manifest.license_records[0], review_status="pending"),),
    )
    with pytest.raises(ManifestValidationError, match="has not passed review"):
        pending.validate(require_approved=True)


def test_preprocessing_preserves_code_unicode_and_metadata(prepared_phase4_data) -> None:
    processed, report, samples, _, _ = prepared_phase4_data
    assert report.records_seen == 16
    assert report.records_accepted == 16
    assert report.records_rejected == 0
    loaded = tuple(iter_prepared_samples(processed))
    assert loaded == samples
    code = next(sample for sample in loaded if sample.sample_id == "phase4-python-add")
    assert code.text == "def add(a, b):\n    return a + b\n"
    unicode_sample = next(sample for sample in loaded if sample.sample_id == "phase4-unicode-code")
    assert "नमस्ते" in unicode_sample.text
    assert unicode_sample.metadata["content_type"] == "code_explanation"


def test_preprocessing_reports_corrupt_and_invalid_utf8_records(tmp_path, phase4_manifest) -> None:
    raw = tmp_path / "invalid.jsonl"
    raw.write_bytes(b'{"id":"valid","source_id":"phase4-original-synthetic","text":"ok"}\n' b"\xff\n")
    source = replace(
        phase4_manifest.sources[0],
        source_locator=raw.name,
        content_hash=file_sha256(raw),
        file_or_sample_count=1,
    )
    manifest = replace(phase4_manifest, sources=(source,))
    output = tmp_path / "processed.jsonl"
    report = preprocess_jsonl(
        raw,
        output,
        manifest,
        PreprocessingConfig(version=manifest.preprocessing_version),
        project_root=tmp_path,
        strict=False,
    )
    assert report.records_accepted == 1
    assert report.records_rejected == 1
    assert report.issues[0].code == "invalid_utf8"


def test_preprocessing_strict_mode_rejects_missing_provenance(tmp_path, phase4_manifest) -> None:
    raw = tmp_path / "missing_source.jsonl"
    raw.write_text(json.dumps({"id": "sample", "text": "x"}) + "\n", encoding="utf-8")
    source = replace(
        phase4_manifest.sources[0],
        source_locator=raw.name,
        content_hash=file_sha256(raw),
        file_or_sample_count=1,
    )
    manifest = replace(phase4_manifest, sources=(source,))
    with pytest.raises(PreprocessingError, match="source_id"):
        preprocess_jsonl(
            raw,
            tmp_path / "processed.jsonl",
            manifest,
            PreprocessingConfig(version=manifest.preprocessing_version),
            project_root=tmp_path,
        )


def test_exact_and_near_duplicate_detection_records_groups() -> None:
    samples = [
        _sample("one", "def add(a):\n    return a + 1\n"),
        _sample("two", "def add(a):\n    return a + 1\n"),
        _sample("three", "def add(a):\n\treturn a + 1\n"),
    ]
    result = deduplicate_samples(samples, DeduplicationConfig(near_duplicate_threshold=0.9))
    assert len(result.exact_groups) == 1
    assert result.near_duplicate_pairs
    assert len({result.group_for(sample.sample_id) for sample in samples}) == 1
    assert len(result.excluded_samples) == 0


def test_split_is_deterministic_and_duplicate_aware() -> None:
    samples = [
        _sample("a", "one", "source-a"),
        _sample("b", "one", "source-a"),
        _sample("c", "two", "source-b"),
        _sample("d", "three", "source-c"),
        _sample("e", "four", "source-d"),
        _sample("f", "five", "source-e"),
    ]
    dedup = deduplicate_samples(samples)
    config = SplitConfig(train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25, seed=7)
    first = split_samples(samples, manifest_id="m", dataset_version="v", config=config, deduplication=dedup)
    second = split_samples(samples, manifest_id="m", dataset_version="v", config=config, deduplication=dedup)
    assert first.split_id == second.split_id
    assert first.sample_to_split == second.sample_to_split
    assert first.sample_to_split["a"] == first.sample_to_split["b"]

    source_config = replace(config, prevent_source_leakage=True)
    source_split = split_samples(samples, manifest_id="m", dataset_version="v", config=source_config, deduplication=dedup)
    for source_id in {sample.source_id for sample in samples}:
        assignments = {
            source_split.sample_to_split[sample.sample_id]
            for sample in samples
            if sample.source_id == source_id
        }
        assert len(assignments) == 1


def test_streaming_reader_batches_without_materializing_dataset(prepared_phase4_data, phase4_tokenizer) -> None:
    processed, _, samples, _, split = prepared_phase4_data
    streamed = tuple(iter_split_samples(processed, split, "train"))
    assert len(streamed) == split.counts["train"]
    batches = tuple(
        iter_token_batches(
            processed,
            split,
            "train",
            phase4_tokenizer,
            batch_size=3,
            max_sequence_length=64,
        )
    )
    assert sum(len(batch.sample_ids) for batch in batches) == split.counts["train"]
    assert all(batch.token_count > 0 for batch in batches)
