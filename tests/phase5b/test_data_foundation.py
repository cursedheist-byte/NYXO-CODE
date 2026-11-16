from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from src.training.data import (
    CodingQualityConfig,
    CodingSchemaError,
    CodingTaskRecord,
    PreparedSample,
    validate_coding_record,
    validate_coding_jsonl,
    validate_coding_records,
)
from src.training.data.manifest import ManifestValidationError


def _record(manifest, **overrides) -> CodingTaskRecord:
    source = manifest.sources[0]
    values = {
        "sample_id": "coding-sample-1",
        "task_type": "code_generation",
        "task_category": "code_generation",
        "instruction": "Write an addition function.",
        "language": "en",
        "source_id": source.source_id,
        "license_record_id": source.license_record_id,
        "preprocessing_version": manifest.preprocessing_version,
        "quality_status": "approved",
        "split_id": "train",
        "programming_language": "python",
        "expected_output": "def add(a, b):\n    return a + b\n",
    }
    values.update(overrides)
    return CodingTaskRecord.create(**values)


def test_schema_preserves_unicode_and_code_formatting(phase4_manifest) -> None:
    record = _record(
        phase4_manifest,
        instruction="Hindi निर्देश: जोड़ने वाला function लिखो।",
        language="hi",
        expected_output="def जोड़ो(a, b):\n    # टिप्पणी\n    return a + b\n",
    )
    restored = CodingTaskRecord.from_dict(record.to_dict())
    assert restored == record
    assert "\n    # टिप्पणी\n" in restored.expected_output


def test_missing_metadata_is_rejected(phase4_manifest) -> None:
    record = _record(phase4_manifest)
    values = record.to_dict()
    del values["license_record_id"]
    with pytest.raises(CodingSchemaError, match="license_record_id"):
        CodingTaskRecord.from_dict(values)


def test_provenance_and_license_status_are_enforced(phase4_manifest) -> None:
    record = _record(phase4_manifest)
    pending = replace(
        phase4_manifest,
        license_records=(replace(phase4_manifest.license_records[0], review_status="pending"),),
    )
    issues = validate_coding_record(record, pending, require_training_approved=True)
    assert issues
    assert issues[0].code == "schema_or_provenance"
    with pytest.raises(ManifestValidationError):
        pending.validate(require_approved=True)


def test_invalid_python_code_and_metadata_are_reported(phase4_manifest) -> None:
    record = _record(
        phase4_manifest,
        code="def broken(:\n    return 1\n",
        expected_output=None,
        metadata={"truncated": True},
    )
    issues = validate_coding_record(record, phase4_manifest, require_training_approved=True)
    codes = {issue.code for issue in issues}
    assert "broken_python_code" in codes
    assert "truncated_content" in codes


def test_duplicate_and_near_duplicate_records_are_rejected(phase4_manifest) -> None:
    first = _record(phase4_manifest, sample_id="first")
    exact = _record(phase4_manifest, sample_id="exact")
    near = _record(
        phase4_manifest,
        sample_id="near",
        instruction="Write an addition function now.",
    )
    report = validate_coding_records(
        [first, exact, near],
        phase4_manifest,
        require_training_approved=True,
        config=CodingQualityConfig(near_duplicate_threshold=0.8),
    )
    assert ("first", "exact") in report.exact_duplicate_ids
    assert report.near_duplicate_pairs
    assert any(issue.code == "exact_duplicate" for issue in report.issues)
    assert any(issue.code == "near_duplicate" for issue in report.issues)


def test_hinglish_and_clarification_metadata_are_supported(phase4_manifest) -> None:
    record = _record(
        phase4_manifest,
        sample_id="hinglish-clarification",
        task_type="structured_requirement",
        task_category="requirement_analysis",
        instruction="Login aur admin products ke liye kaun se decisions missing hain?",
        language="hinglish",
        expected_output="Clarify database and authentication choices.",
        ambiguity_status="clarification_needed",
        clarification_required=True,
    )
    assert not validate_coding_record(record, phase4_manifest)


def test_quality_report_counts_only_valid_records(phase4_manifest) -> None:
    valid = _record(phase4_manifest, sample_id="valid")
    invalid = _record(phase4_manifest, sample_id="secret", expected_output="api_key='not-a-real-secret-value'")
    report = validate_coding_records([valid, invalid], phase4_manifest)
    assert report.records_seen == 2
    assert report.records_accepted == 1
    assert report.records_rejected == 1
    assert any(issue.code == "secret_or_credential" for issue in report.issues)


def test_coding_jsonl_reports_invalid_encoding_and_json(tmp_path, phase4_manifest) -> None:
    raw = tmp_path / "coding.jsonl"
    raw.write_bytes(b"{not-json}\n\xff\n")
    report = validate_coding_jsonl(raw, phase4_manifest)
    assert report.records_seen == 2
    assert {issue.code for issue in report.issues} == {"invalid_record", "invalid_utf8"}
