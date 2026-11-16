"""Deterministic, code-preserving JSONL preprocessing."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from .manifest import DatasetManifest


class PreprocessingError(ValueError):
    """Raised for a malformed record in strict preprocessing mode."""


@dataclass(frozen=True)
class PreprocessingConfig:
    version: str = "phase4-preprocess-0.1"
    max_characters: int = 100_000
    reject_empty: bool = True
    reject_explicitly_truncated: bool = True
    require_source_id: bool = True

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("preprocessing version must not be empty")
        if self.max_characters < 1:
            raise ValueError("max_characters must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreparedSample:
    sample_id: str
    source_id: str
    text: str
    content_sha256: str
    metadata: dict[str, Any]
    preprocessing_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source_id": self.source_id,
            "text": self.text,
            "content_sha256": self.content_sha256,
            "metadata": self.metadata,
            "preprocessing_version": self.preprocessing_version,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "PreparedSample":
        sample = cls(
            sample_id=str(values.get("sample_id", "")),
            source_id=str(values.get("source_id", "")),
            text=str(values.get("text", "")),
            content_sha256=str(values.get("content_sha256", "")),
            metadata=dict(values.get("metadata", {})),
            preprocessing_version=str(values.get("preprocessing_version", "")),
        )
        expected_hash = hashlib.sha256(sample.text.encode("utf-8")).hexdigest()
        if not sample.sample_id or not sample.source_id or not sample.preprocessing_version:
            raise PreprocessingError("Processed sample is missing identity or preprocessing metadata")
        if sample.content_sha256 != expected_hash:
            raise PreprocessingError(f"Processed sample {sample.sample_id!r} has an invalid content hash")
        return sample


@dataclass(frozen=True)
class QualityIssue:
    line_number: int
    sample_id: str | None
    code: str
    message: str
    severity: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PreprocessingReport:
    preprocessing_version: str
    input_path: str
    output_path: str | None
    records_seen: int = 0
    records_accepted: int = 0
    records_rejected: int = 0
    issues: list[QualityIssue] | None = None
    language_counts: dict[str, int] | None = None
    programming_language_counts: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if self.issues is None:
            self.issues = []
        if self.language_counts is None:
            self.language_counts = {}
        if self.programming_language_counts is None:
            self.programming_language_counts = {}

    def add_issue(self, issue: QualityIssue) -> None:
        assert self.issues is not None
        self.issues.append(issue)
        self.records_rejected += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "preprocessing_version": self.preprocessing_version,
            "input_path": self.input_path,
            "output_path": self.output_path,
            "records_seen": self.records_seen,
            "records_accepted": self.records_accepted,
            "records_rejected": self.records_rejected,
            "issues": [issue.to_dict() for issue in self.issues or []],
            "language_counts": self.language_counts,
            "programming_language_counts": self.programming_language_counts,
        }


def _infer_language(text: str, supplied: Any) -> str:
    if isinstance(supplied, str) and supplied.strip():
        return supplied
    if re.search(r"[\u0900-\u097F]", text):
        return "hi-or-code-switched"
    if text.strip():
        return "en-or-code"
    return "unknown"


def _infer_programming_language(text: str, supplied: Any) -> str:
    if isinstance(supplied, str) and supplied.strip():
        return supplied
    stripped = text.lstrip()
    if re.search(r"\b(def|import|from)\b", text) or "return " in text:
        return "python"
    if re.search(r"\b(const|let|function)\b|=>", text):
        return "javascript"
    if stripped.startswith("<") and re.search(r"</?[A-Za-z]", stripped):
        return "html"
    if re.match(r"\s*[\[{]", text) and '"' in text:
        return "json"
    if re.search(r"\b(SELECT|INSERT|UPDATE|DELETE)\b", text, re.IGNORECASE):
        return "sql"
    if re.search(r"\b(python|pytest|bash|sh)\b", text):
        return "shell-or-command"
    return "none"


def infer_metadata(record: dict[str, Any], text: str) -> dict[str, Any]:
    raw_supplied = record.get("metadata", {})
    supplied = dict(raw_supplied) if isinstance(raw_supplied, dict) else {}
    metadata: dict[str, Any] = {
        "language": _infer_language(text, record.get("language", supplied.get("language"))),
        "programming_language": _infer_programming_language(
            text, record.get("programming_language", supplied.get("programming_language"))
        ),
        "content_type": record.get("content_type", supplied.get("content_type", "unclassified")),
        "task_category": record.get("task_category", supplied.get("task_category", "unclassified")),
        "difficulty": record.get("difficulty", supplied.get("difficulty", "unspecified")),
        "framework": record.get("framework", supplied.get("framework", "none")),
        "input_output_structure": record.get(
            "input_output_structure", supplied.get("input_output_structure", "unspecified")
        ),
        "context_requirements": record.get(
            "context_requirements", supplied.get("context_requirements", "single_sample")
        ),
        "instruction_language": record.get(
            "instruction_language", supplied.get("instruction_language", "unspecified")
        ),
        "clarification_required": bool(
            record.get("clarification_required", supplied.get("clarification_required", False))
        ),
    }
    for key, value in supplied.items():
        metadata.setdefault(key, value)
    return metadata


def _decode_jsonl(path: str | Path) -> Iterator[tuple[int, dict[str, Any] | None, QualityIssue | None]]:
    with Path(path).open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                line = raw_line.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                yield line_number, None, QualityIssue(
                    line_number, None, "invalid_utf8", f"Invalid UTF-8: {exc}"
                )
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                yield line_number, None, QualityIssue(
                    line_number, None, "corrupt_json", f"Invalid JSON: {exc.msg}"
                )
                continue
            if not isinstance(value, dict):
                yield line_number, None, QualityIssue(
                    line_number, None, "record_not_object", "JSONL records must be objects"
                )
                continue
            yield line_number, value, None


def _prepare_record(
    record: dict[str, Any],
    line_number: int,
    config: PreprocessingConfig,
    source_ids: set[str],
) -> tuple[PreparedSample | None, QualityIssue | None]:
    sample_id = record.get("id", record.get("sample_id"))
    sample_id_text = sample_id if isinstance(sample_id, str) else None
    if not sample_id_text or not sample_id_text.strip():
        return None, QualityIssue(line_number, sample_id_text, "missing_sample_id", "Record needs a non-empty id")
    text = record.get("text")
    if not isinstance(text, str):
        return None, QualityIssue(line_number, sample_id_text, "invalid_text", "Record text must be a string")
    source_id = record.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        if config.require_source_id:
            return None, QualityIssue(line_number, sample_id_text, "missing_source_id", "Record needs source_id")
        source_id = next(iter(source_ids), "")
    if source_id not in source_ids:
        return None, QualityIssue(
            line_number, sample_id_text, "unknown_source_id", f"Unknown source_id: {source_id}"
        )
    if config.reject_empty and not text.strip():
        return None, QualityIssue(line_number, sample_id_text, "empty_sample", "Text is empty or whitespace-only")
    supplied_metadata = record.get("metadata", {})
    if not isinstance(supplied_metadata, dict):
        return None, QualityIssue(
            line_number, sample_id_text, "invalid_metadata", "metadata must be an object when provided"
        )
    if config.reject_explicitly_truncated and (
        record.get("truncated") is True or supplied_metadata.get("truncated") is True
    ):
        return None, QualityIssue(line_number, sample_id_text, "truncated_sample", "Record is marked truncated")
    if len(text) > config.max_characters:
        return None, QualityIssue(
            line_number, sample_id_text, "truncated_sample", "Text exceeds configured maximum length"
        )
    metadata = infer_metadata(record, text)
    return (
        PreparedSample(
            sample_id=sample_id_text,
            source_id=source_id,
            text=text,
            content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            metadata=metadata,
            preprocessing_version=config.version,
        ),
        None,
    )


def preprocess_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    manifest: DatasetManifest,
    config: PreprocessingConfig,
    *,
    project_root: str | Path,
    strict: bool = True,
) -> PreprocessingReport:
    """Validate and transform JSONL incrementally without changing sample text."""

    manifest.verify_sources(project_root)
    source_ids = {source.source_id for source in manifest.sources}
    if config.version != manifest.preprocessing_version:
        raise PreprocessingError(
            f"Preprocessing version {config.version!r} does not match manifest {manifest.preprocessing_version!r}"
        )
    input_file = Path(input_path)
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    report = PreprocessingReport(config.version, str(input_file), str(output_file))
    seen_ids: set[str] = set()
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output_file.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            for line_number, record, issue in _decode_jsonl(input_file):
                report.records_seen += 1
                if issue is not None:
                    report.add_issue(issue)
                    if strict:
                        raise PreprocessingError(issue.message)
                    continue
                assert record is not None
                prepared, issue = _prepare_record(record, line_number, config, source_ids)
                if issue is not None:
                    report.add_issue(issue)
                    if strict:
                        raise PreprocessingError(issue.message)
                    continue
                assert prepared is not None
                if prepared.sample_id in seen_ids:
                    duplicate_issue = QualityIssue(
                        line_number,
                        prepared.sample_id,
                        "duplicate_sample_id",
                        f"Duplicate sample ID: {prepared.sample_id}",
                    )
                    report.add_issue(duplicate_issue)
                    if strict:
                        raise PreprocessingError(duplicate_issue.message)
                    continue
                seen_ids.add(prepared.sample_id)
                language = str(prepared.metadata["language"])
                programming_language = str(prepared.metadata["programming_language"])
                assert report.language_counts is not None
                assert report.programming_language_counts is not None
                report.language_counts[language] = report.language_counts.get(language, 0) + 1
                report.programming_language_counts[programming_language] = (
                    report.programming_language_counts.get(programming_language, 0) + 1
                )
                temporary.write(json.dumps(prepared.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
                report.records_accepted += 1
        os.replace(temporary_path, output_file)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return report
