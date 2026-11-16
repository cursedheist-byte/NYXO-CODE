"""Versioned coding-task records and provenance-aware quality validation.

This module defines the data contract for future coding-specialized corpora.  It
does not acquire data and it never rewrites code or natural-language content.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping

from .manifest import DatasetManifest, ManifestValidationError

CODING_SCHEMA_VERSION = 1
CODING_TASK_TYPES = frozenset(
    {
        "single_turn",
        "multi_turn",
        "code_explanation",
        "debugging",
        "multi_file_project",
        "structured_requirement",
        "error_to_fix",
        "code_generation",
        "code_completion",
        "evaluation_only",
    }
)
CODING_TASK_CATEGORIES = frozenset(
    {
        "programming_fundamentals",
        "code_generation",
        "code_completion",
        "debugging",
        "code_understanding",
        "refactoring_optimization",
        "software_engineering",
        "repository_engineering",
        "ui_web_development",
        "instruction_understanding",
        "requirement_analysis",
        "multilingual_instruction",
        "evaluation_only",
    }
)
PROGRAMMING_LANGUAGES = frozenset(
    {
        "python",
        "javascript",
        "typescript",
        "c",
        "cpp",
        "csharp",
        "java",
        "rust",
        "go",
        "html",
        "css",
        "sql",
        "shell",
        "json",
        "yaml",
        "markdown",
    }
)
SPLIT_NAMES = frozenset({"train", "validation", "development", "test", "evaluation"})
QUALITY_STATUSES = frozenset({"pending", "approved", "needs_review", "rejected"})
AMBIGUITY_STATUSES = frozenset(
    {"not_assessed", "clear", "ambiguous", "clarification_needed", "incomplete", "contradictory"}
)


class CodingSchemaError(ValueError):
    """Raised when a coding-task record violates the versioned contract."""


def _non_empty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CodingSchemaError(f"{field} must be a non-empty string")
    return value


def _optional_text(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise CodingSchemaError(f"{field} must be a string when provided")
    return value


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, str) for item in value):
        raise CodingSchemaError(f"{field} must be a list of strings")
    return tuple(value)


def _mapping_tuple(value: Any, field: str) -> tuple[dict[str, Any], ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or any(not isinstance(item, dict) for item in value):
        raise CodingSchemaError(f"{field} must be a list of objects")
    return tuple(dict(item) for item in value)


@dataclass(frozen=True)
class CodingTaskRecord:
    """A provenance-linked coding or instruction-understanding example.

    Optional fields remain absent from serialized output when they are not
    relevant.  The required provenance fields are intentionally present on
    every record, including evaluation-only records.
    """

    schema_version: int
    sample_id: str
    task_type: str
    task_category: str
    instruction: str | None
    language: str
    source_id: str
    license_record_id: str
    content_hash: str
    preprocessing_version: str
    quality_status: str
    split_id: str
    input_context: str | None = None
    programming_language: str | None = None
    code: str | None = None
    expected_output: str | None = None
    explanation: str | None = None
    difficulty: str | None = None
    required_context: str = "single_sample"
    ambiguity_status: str = "not_assessed"
    clarification_required: bool = False
    turns: tuple[dict[str, Any], ...] = ()
    files: tuple[dict[str, Any], ...] = ()
    tests: tuple[dict[str, Any], ...] = ()
    source_record_ids: tuple[str, ...] = ()
    evaluation_only: bool = False
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CodingTaskRecord":
        if not isinstance(values, Mapping):
            raise CodingSchemaError("coding task record must be an object")
        try:
            record = cls(
                schema_version=int(values.get("schema_version", 0)),
                sample_id=str(values.get("sample_id", "")),
                task_type=str(values.get("task_type", "")),
                task_category=str(values.get("task_category", "")),
                instruction=_optional_text(values.get("instruction"), "instruction"),
                language=str(values.get("language", "")),
                source_id=str(values.get("source_id", "")),
                license_record_id=str(values.get("license_record_id", "")),
                content_hash=str(values.get("content_hash", "")),
                preprocessing_version=str(values.get("preprocessing_version", "")),
                quality_status=str(values.get("quality_status", "")),
                split_id=str(values.get("split_id", "")),
                input_context=_optional_text(values.get("input_context"), "input_context"),
                programming_language=_optional_text(
                    values.get("programming_language"), "programming_language"
                ),
                code=_optional_text(values.get("code"), "code"),
                expected_output=_optional_text(values.get("expected_output"), "expected_output"),
                explanation=_optional_text(values.get("explanation"), "explanation"),
                difficulty=_optional_text(values.get("difficulty"), "difficulty"),
                required_context=str(values.get("required_context", "single_sample")),
                ambiguity_status=str(values.get("ambiguity_status", "not_assessed")),
                clarification_required=bool(values.get("clarification_required", False)),
                turns=_mapping_tuple(values.get("turns"), "turns"),
                files=_mapping_tuple(values.get("files"), "files"),
                tests=_mapping_tuple(values.get("tests"), "tests"),
                source_record_ids=_string_tuple(values.get("source_record_ids"), "source_record_ids"),
                evaluation_only=bool(values.get("evaluation_only", False)),
                metadata=dict(values.get("metadata", {})) if values.get("metadata") is not None else None,
            )
        except (TypeError, ValueError) as exc:
            raise CodingSchemaError(f"Invalid coding task field: {exc}") from exc
        record.validate()
        return record

    @classmethod
    def create(cls, **values: Any) -> "CodingTaskRecord":
        """Build a record and calculate its canonical content hash."""

        values.setdefault("schema_version", CODING_SCHEMA_VERSION)
        values.setdefault("quality_status", "pending")
        values.setdefault("split_id", "train")
        values.setdefault("metadata", None)
        candidate = cls(
            schema_version=int(values["schema_version"]),
            sample_id=str(values.get("sample_id", "")),
            task_type=str(values.get("task_type", "")),
            task_category=str(values.get("task_category", "")),
            instruction=_optional_text(values.get("instruction"), "instruction"),
            language=str(values.get("language", "")),
            source_id=str(values.get("source_id", "")),
            license_record_id=str(values.get("license_record_id", "")),
            content_hash="",
            preprocessing_version=str(values.get("preprocessing_version", "")),
            quality_status=str(values.get("quality_status", "")),
            split_id=str(values.get("split_id", "")),
            input_context=_optional_text(values.get("input_context"), "input_context"),
            programming_language=_optional_text(values.get("programming_language"), "programming_language"),
            code=_optional_text(values.get("code"), "code"),
            expected_output=_optional_text(values.get("expected_output"), "expected_output"),
            explanation=_optional_text(values.get("explanation"), "explanation"),
            difficulty=_optional_text(values.get("difficulty"), "difficulty"),
            required_context=str(values.get("required_context", "single_sample")),
            ambiguity_status=str(values.get("ambiguity_status", "not_assessed")),
            clarification_required=bool(values.get("clarification_required", False)),
            turns=_mapping_tuple(values.get("turns"), "turns"),
            files=_mapping_tuple(values.get("files"), "files"),
            tests=_mapping_tuple(values.get("tests"), "tests"),
            source_record_ids=_string_tuple(values.get("source_record_ids"), "source_record_ids"),
            evaluation_only=bool(values.get("evaluation_only", False)),
            metadata=dict(values.get("metadata", {})) if values.get("metadata") is not None else None,
        )
        built = replace(candidate, content_hash=candidate.expected_content_hash())
        built.validate()
        return built

    def content_payload(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "task_category": self.task_category,
            "instruction": self.instruction,
            "language": self.language,
            "input_context": self.input_context,
            "programming_language": self.programming_language,
            "code": self.code,
            "expected_output": self.expected_output,
            "explanation": self.explanation,
            "required_context": self.required_context,
            "ambiguity_status": self.ambiguity_status,
            "clarification_required": self.clarification_required,
            "turns": list(self.turns),
            "files": list(self.files),
            "tests": list(self.tests),
        }

    def expected_content_hash(self) -> str:
        canonical = json.dumps(
            self.content_payload(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def content_text(self) -> str:
        """Return content for contamination checks without normalizing storage."""

        sections = [
            self.instruction or "",
            self.input_context or "",
            self.code or "",
            self.expected_output or "",
            self.explanation or "",
        ]
        sections.extend(f"{item.get('path', '')}\n{item.get('content', '')}" for item in self.files)
        sections.extend(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in self.turns)
        sections.extend(json.dumps(item, ensure_ascii=False, sort_keys=True) for item in self.tests)
        return "\n\n".join(sections)

    def to_dict(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            "schema_version": self.schema_version,
            "sample_id": self.sample_id,
            "task_type": self.task_type,
            "task_category": self.task_category,
            "instruction": self.instruction,
            "language": self.language,
            "source_id": self.source_id,
            "license_record_id": self.license_record_id,
            "content_hash": self.content_hash,
            "preprocessing_version": self.preprocessing_version,
            "quality_status": self.quality_status,
            "split_id": self.split_id,
            "required_context": self.required_context,
            "ambiguity_status": self.ambiguity_status,
            "clarification_required": self.clarification_required,
            "evaluation_only": self.evaluation_only,
        }
        optional = {
            "input_context": self.input_context,
            "programming_language": self.programming_language,
            "code": self.code,
            "expected_output": self.expected_output,
            "explanation": self.explanation,
            "difficulty": self.difficulty,
            "turns": list(self.turns),
            "files": list(self.files),
            "tests": list(self.tests),
            "source_record_ids": list(self.source_record_ids),
            "metadata": self.metadata,
        }
        values.update({key: value for key, value in optional.items() if value is not None and value not in ((), [])})
        return values

    def validate(self) -> None:
        if self.schema_version != CODING_SCHEMA_VERSION:
            raise CodingSchemaError(f"Unsupported coding schema version: {self.schema_version}")
        for field in (
            "sample_id",
            "task_type",
            "task_category",
            "language",
            "source_id",
            "license_record_id",
            "content_hash",
            "preprocessing_version",
            "quality_status",
            "split_id",
            "required_context",
            "ambiguity_status",
        ):
            _non_empty(getattr(self, field), field)
        if self.instruction is None and not (
            self.task_type == "code_completion" and (self.code is not None or self.input_context is not None)
        ):
            raise CodingSchemaError("instruction is required for this task type")
        if self.task_type not in CODING_TASK_TYPES:
            raise CodingSchemaError(f"Unknown task_type: {self.task_type}")
        if self.task_category not in CODING_TASK_CATEGORIES:
            raise CodingSchemaError(f"Unknown task_category: {self.task_category}")
        if self.programming_language is not None and self.programming_language not in PROGRAMMING_LANGUAGES:
            raise CodingSchemaError(f"Unknown programming_language: {self.programming_language}")
        if self.quality_status not in QUALITY_STATUSES:
            raise CodingSchemaError(f"Unknown quality_status: {self.quality_status}")
        if self.split_id not in SPLIT_NAMES:
            raise CodingSchemaError(f"Unknown split_id: {self.split_id}")
        if self.evaluation_only and self.split_id == "train":
            raise CodingSchemaError("evaluation_only records cannot use the train split")
        if len(self.content_hash) != 64 or any(char not in "0123456789abcdef" for char in self.content_hash.lower()):
            raise CodingSchemaError("content_hash must be a SHA-256 hexadecimal digest")
        if self.ambiguity_status not in AMBIGUITY_STATUSES:
            raise CodingSchemaError(f"Unknown ambiguity_status: {self.ambiguity_status}")
        if self.clarification_required and self.ambiguity_status not in {
            "ambiguous",
            "clarification_needed",
            "incomplete",
            "contradictory",
        }:
            raise CodingSchemaError("clarification_required conflicts with ambiguity_status")
        if self.required_context == "multi_file" and not self.files and not self.input_context:
            raise CodingSchemaError("multi_file context requires files or input_context")
        if self.task_type in {"code_generation", "code_completion", "debugging", "error_to_fix"}:
            if self.code is None and self.expected_output is None:
                raise CodingSchemaError(f"{self.task_type} requires code or expected_output")
        if self.task_type == "code_explanation" and self.code is None:
            raise CodingSchemaError("code_explanation requires code")
        if self.task_type == "code_explanation" and not (self.explanation or self.expected_output):
            raise CodingSchemaError("code_explanation requires explanation or expected_output")
        file_paths = [item.get("path") for item in self.files]
        if any(not isinstance(path, str) or not path for path in file_paths):
            raise CodingSchemaError("every file context entry requires a non-empty path")
        if len(set(file_paths)) != len(file_paths):
            raise CodingSchemaError("file context contains duplicate paths")
        if any(not isinstance(item.get("content", ""), str) for item in self.files):
            raise CodingSchemaError("file context content must be strings")
        for turn in self.turns:
            if not isinstance(turn.get("role"), str) or not isinstance(turn.get("content"), str):
                raise CodingSchemaError("turns require string role and content")
        if self.content_hash != self.expected_content_hash():
            raise CodingSchemaError(f"content_hash does not match canonical content for {self.sample_id!r}")


@dataclass(frozen=True)
class CodingQualityConfig:
    """Quality policy; thresholds are versioned with the report."""

    version: str = "phase5b-quality-0.1"
    near_duplicate_threshold: float = 0.92
    reject_exact_duplicates: bool = True
    reject_near_duplicates: bool = True
    check_python_syntax: bool = True
    reject_secrets: bool = True
    reject_personal_data: bool = True
    require_approved_quality: bool = True

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("quality policy version must not be empty")
        if not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CodingQualityIssue:
    sample_id: str | None
    code: str
    message: str
    severity: str = "error"
    line_number: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CodingQualityReport:
    schema_version: int
    quality_policy: dict[str, Any]
    input_path: str | None = None
    records_seen: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    issues: list[CodingQualityIssue] | None = None
    exact_duplicate_ids: list[tuple[str, str]] | None = None
    near_duplicate_pairs: list[tuple[str, str, float]] | None = None
    task_category_counts: dict[str, int] | None = None
    programming_language_counts: dict[str, int] | None = None
    _rejected_keys: set[str] | None = None

    def __post_init__(self) -> None:
        self.issues = [] if self.issues is None else self.issues
        self.exact_duplicate_ids = [] if self.exact_duplicate_ids is None else self.exact_duplicate_ids
        self.near_duplicate_pairs = [] if self.near_duplicate_pairs is None else self.near_duplicate_pairs
        self.task_category_counts = {} if self.task_category_counts is None else self.task_category_counts
        self.programming_language_counts = (
            {} if self.programming_language_counts is None else self.programming_language_counts
        )
        self._rejected_keys = set() if self._rejected_keys is None else self._rejected_keys

    def add_issue(self, issue: CodingQualityIssue) -> None:
        assert self.issues is not None
        self.issues.append(issue)
        if issue.severity == "error":
            key = f"sample:{issue.sample_id}" if issue.sample_id else f"line:{issue.line_number}"
            assert self._rejected_keys is not None
            self._rejected_keys.add(key)
            self.records_rejected = len(self._rejected_keys)

    @property
    def error_count(self) -> int:
        return sum(issue.severity == "error" for issue in self.issues or [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "quality_policy": self.quality_policy,
            "input_path": self.input_path,
            "records_seen": self.records_seen,
            "records_accepted": self.records_accepted,
            "records_rejected": self.records_rejected,
            "issues": [issue.to_dict() for issue in self.issues or []],
            "exact_duplicate_ids": [list(pair) for pair in self.exact_duplicate_ids or []],
            "near_duplicate_pairs": [list(pair) for pair in self.near_duplicate_pairs or []],
            "task_category_counts": self.task_category_counts,
            "programming_language_counts": self.programming_language_counts,
        }


SECRET_PATTERNS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|password|token)\s*[:=]\s*['\"]?[^\s'\"]{8,}"),
)
PERSONAL_DATA_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b(?:\+?\d[\d .-]{8,}\d)\b"),
)


def _record_content(record: CodingTaskRecord) -> str:
    return record.content_text()


def _validate_provenance(
    record: CodingTaskRecord,
    manifest: DatasetManifest,
    *,
    require_training_approved: bool,
    expected_preprocessing_version: str | None,
) -> None:
    manifest.validate(require_approved=require_training_approved)
    source = manifest.source(record.source_id)
    licenses = {item.record_id: item for item in manifest.license_records}
    license_record = licenses.get(record.license_record_id)
    if license_record is None:
        raise CodingSchemaError(f"Unknown license_record_id: {record.license_record_id}")
    if source.license_record_id != record.license_record_id:
        raise CodingSchemaError("record license_record_id does not match its source manifest record")
    if license_record.review_status != "approved":
        raise CodingSchemaError(f"License {license_record.record_id!r} is not approved")
    if require_training_approved and not record.evaluation_only and record.quality_status != "approved":
        raise CodingSchemaError("training records require quality_status='approved'")
    if expected_preprocessing_version and record.preprocessing_version != expected_preprocessing_version:
        raise CodingSchemaError(
            f"preprocessing version {record.preprocessing_version!r} does not match {expected_preprocessing_version!r}"
        )


def validate_coding_record(
    record: CodingTaskRecord,
    manifest: DatasetManifest,
    *,
    config: CodingQualityConfig | None = None,
    require_training_approved: bool = False,
    expected_preprocessing_version: str | None = None,
) -> tuple[CodingQualityIssue, ...]:
    """Return quality/provenance issues without changing the record."""

    policy = config or CodingQualityConfig()
    issues: list[CodingQualityIssue] = []
    try:
        record.validate()
        _validate_provenance(
            record,
            manifest,
            require_training_approved=require_training_approved,
            expected_preprocessing_version=expected_preprocessing_version,
        )
    except (CodingSchemaError, ManifestValidationError, KeyError) as exc:
        return (CodingQualityIssue(record.sample_id or None, "schema_or_provenance", str(exc)),)

    content = _record_content(record)
    metadata_text = json.dumps(record.metadata or {}, ensure_ascii=False, sort_keys=True)
    if not content.strip():
        issues.append(CodingQualityIssue(record.sample_id, "empty_content", "Record has no non-whitespace content"))
    if record.code is not None and not record.code.strip():
        issues.append(CodingQualityIssue(record.sample_id, "empty_code", "Code field is empty"))
    if record.expected_output is not None and not record.expected_output.strip():
        issues.append(CodingQualityIssue(record.sample_id, "empty_expected_output", "Expected output is empty"))
    metadata = record.metadata or {}
    if metadata.get("truncated") is True or metadata.get("is_truncated") is True:
        issues.append(CodingQualityIssue(record.sample_id, "truncated_content", "Record is marked truncated"))
    scan_text = f"{content}\n{metadata_text}"
    if policy.reject_secrets and any(pattern.search(scan_text) for pattern in SECRET_PATTERNS):
        issues.append(CodingQualityIssue(record.sample_id, "secret_or_credential", "Possible secret or credential detected"))
    if policy.reject_personal_data and any(pattern.search(scan_text) for pattern in PERSONAL_DATA_PATTERNS):
        issues.append(CodingQualityIssue(record.sample_id, "personal_data", "Possible personal data detected"))
    if metadata.get("proprietary") is True or metadata.get("rights_status") in {"proprietary", "unknown", "ambiguous"}:
        issues.append(CodingQualityIssue(record.sample_id, "unapproved_proprietary_material", "Record is marked proprietary or rights-uncertain"))
    if record.required_context == "multi_file" and not record.files and not record.input_context:
        issues.append(CodingQualityIssue(record.sample_id, "missing_context", "Multi-file task has no file or context payload"))
    if record.task_type == "code_explanation" and not (record.explanation or record.expected_output):
        issues.append(CodingQualityIssue(record.sample_id, "unexplained_output", "Code explanation task has no explanation"))
    if record.clarification_required and record.ambiguity_status == "clear":
        issues.append(CodingQualityIssue(record.sample_id, "contradictory_metadata", "Clarification is required but ambiguity is marked clear"))
    if record.code is not None and record.programming_language is None:
        issues.append(CodingQualityIssue(record.sample_id, "missing_language_label", "Code requires programming_language metadata"))
    if policy.check_python_syntax and record.code and record.programming_language == "python":
        try:
            ast.parse(record.code)
        except SyntaxError as exc:
            issues.append(CodingQualityIssue(record.sample_id, "broken_python_code", f"Python syntax error: {exc.msg}"))
    if policy.require_approved_quality and not record.evaluation_only and record.quality_status != "approved":
        issues.append(CodingQualityIssue(record.sample_id, "quality_not_approved", "Training record is not quality-approved"))
    return tuple(issues)


def validate_coding_records(
    records: Iterable[CodingTaskRecord],
    manifest: DatasetManifest,
    *,
    config: CodingQualityConfig | None = None,
    require_training_approved: bool = False,
    expected_preprocessing_version: str | None = None,
    input_path: str | None = None,
) -> CodingQualityReport:
    """Validate records, exact duplicates, and lightweight near duplicates."""

    policy = config or CodingQualityConfig()
    ordered = list(records)
    report = CodingQualityReport(CODING_SCHEMA_VERSION, policy.to_dict(), input_path=input_path)
    valid_records: list[CodingTaskRecord] = []
    for record in ordered:
        report.records_seen += 1
        issues = validate_coding_record(
            record,
            manifest,
            config=policy,
            require_training_approved=require_training_approved,
            expected_preprocessing_version=expected_preprocessing_version,
        )
        for issue in issues:
            report.add_issue(issue)
        if not issues:
            valid_records.append(record)
            assert report.task_category_counts is not None
            report.task_category_counts[record.task_category] = report.task_category_counts.get(record.task_category, 0) + 1
            if record.programming_language:
                assert report.programming_language_counts is not None
                report.programming_language_counts[record.programming_language] = (
                    report.programming_language_counts.get(record.programming_language, 0) + 1
                )

    by_hash: dict[str, CodingTaskRecord] = {}
    for record in valid_records:
        keeper = by_hash.get(record.content_hash)
        if keeper is not None:
            assert report.exact_duplicate_ids is not None
            report.exact_duplicate_ids.append((keeper.sample_id, record.sample_id))
            if policy.reject_exact_duplicates:
                report.add_issue(CodingQualityIssue(record.sample_id, "exact_duplicate", f"Duplicate of {keeper.sample_id}"))
        else:
            by_hash[record.content_hash] = record
    for index, first in enumerate(valid_records):
        for second in valid_records[index + 1 :]:
            if first.content_hash == second.content_hash:
                continue
            similarity = SequenceMatcher(None, first.content_text(), second.content_text(), autojunk=False).ratio()
            if similarity >= policy.near_duplicate_threshold:
                assert report.near_duplicate_pairs is not None
                report.near_duplicate_pairs.append((first.sample_id, second.sample_id, similarity))
                if policy.reject_near_duplicates:
                    report.add_issue(
                        CodingQualityIssue(
                            second.sample_id,
                            "near_duplicate",
                            f"Near duplicate of {first.sample_id} at similarity {similarity:.4f}",
                        )
                    )
    report.records_accepted = max(0, report.records_seen - report.records_rejected)
    return report


def load_coding_jsonl(
    path: str | Path,
    *,
    report: CodingQualityReport | None = None,
) -> tuple[list[CodingTaskRecord], CodingQualityReport]:
    """Decode a coding JSONL file while reporting encoding and JSON failures."""

    policy = CodingQualityConfig()
    result = report or CodingQualityReport(CODING_SCHEMA_VERSION, policy.to_dict(), input_path=str(path))
    records: list[CodingTaskRecord] = []
    with Path(path).open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            result.records_seen += 1
            try:
                line = raw_line.decode("utf-8", errors="strict")
                values = json.loads(line)
                record = CodingTaskRecord.from_dict(values)
            except UnicodeDecodeError as exc:
                result.add_issue(CodingQualityIssue(None, "invalid_utf8", str(exc), line_number=line_number))
                continue
            except (json.JSONDecodeError, CodingSchemaError, TypeError) as exc:
                result.add_issue(CodingQualityIssue(None, "invalid_record", str(exc), line_number=line_number))
                continue
            records.append(record)
    return records, result


def validate_coding_jsonl(
    path: str | Path,
    manifest: DatasetManifest,
    *,
    config: CodingQualityConfig | None = None,
    require_training_approved: bool = False,
    expected_preprocessing_version: str | None = None,
) -> CodingQualityReport:
    """Parse and quality-check a coding JSONL file without rewriting it."""

    parsed, parse_report = load_coding_jsonl(path)
    quality = validate_coding_records(
        parsed,
        manifest,
        config=config,
        require_training_approved=require_training_approved,
        expected_preprocessing_version=expected_preprocessing_version,
        input_path=str(path),
    )
    parse_issues = parse_report.issues or []
    quality.issues = [*parse_issues, *(quality.issues or [])]
    quality.records_seen = parse_report.records_seen
    quality.records_rejected = sum(issue.severity == "error" for issue in quality.issues)
    quality.records_accepted = max(0, quality.records_seen - quality.records_rejected)
    return quality
