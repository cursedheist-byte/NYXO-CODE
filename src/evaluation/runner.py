"""Versioned coding evaluation tasks and deterministic baseline execution."""

from __future__ import annotations

import ast
import hashlib
import json
import time
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from src.model import DecoderOnlyTransformer, generate_text, tokenizer_artifact_id
from src.tokenizer import NyxoTokenizer
from src.training.data.coding import CODING_TASK_CATEGORIES, PROGRAMMING_LANGUAGES
from src.training.data.manifest import DatasetManifest, file_sha256

EVALUATION_SCHEMA_VERSION = 1
EVALUATION_TASK_TYPES = frozenset(
    {
        "intent_extraction",
        "requirement_extraction",
        "ambiguity_detection",
        "clarification_decision",
        "code_generation",
        "code_completion",
        "debugging",
        "code_explanation",
        "refactoring",
        "repository_engineering",
        "software_engineering",
    }
)
EVALUATION_CHECKERS = frozenset(
    {"exact_match", "contains", "non_empty", "python_syntax", "manual_review"}
)


class EvaluationTaskError(ValueError):
    """Raised when an evaluation task is malformed or unsafe to score."""


def _canonical_content(payload: Mapping[str, Any]) -> str:
    return json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class EvaluationTask:
    schema_version: int
    task_id: str
    task_type: str
    task_category: str
    prompt: str
    source_id: str
    license_record_id: str
    content_hash: str
    evaluation_version: str
    split_id: str
    evaluation_only: bool = True
    programming_language: str | None = None
    expected_output: str | None = None
    checker: str = "manual_review"
    metadata: dict[str, Any] | None = None

    @classmethod
    def create(cls, **values: Any) -> "EvaluationTask":
        values.setdefault("schema_version", EVALUATION_SCHEMA_VERSION)
        values.setdefault("evaluation_only", True)
        values.setdefault("checker", "manual_review")
        candidate = cls(
            schema_version=int(values.get("schema_version", 0)),
            task_id=str(values.get("task_id", "")),
            task_type=str(values.get("task_type", "")),
            task_category=str(values.get("task_category", "")),
            prompt=str(values.get("prompt", "")),
            source_id=str(values.get("source_id", "")),
            license_record_id=str(values.get("license_record_id", "")),
            content_hash="",
            evaluation_version=str(values.get("evaluation_version", "")),
            split_id=str(values.get("split_id", "")),
            evaluation_only=bool(values.get("evaluation_only", True)),
            programming_language=values.get("programming_language"),
            expected_output=values.get("expected_output"),
            checker=str(values.get("checker", "manual_review")),
            metadata=dict(values.get("metadata", {})) if values.get("metadata") is not None else None,
        )
        payload = candidate.content_payload()
        digest = hashlib.sha256(_canonical_content(payload).encode("utf-8")).hexdigest()
        built = cls(**{**asdict(candidate), "content_hash": digest})
        built.validate()
        return built

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "EvaluationTask":
        if not isinstance(values, Mapping):
            raise EvaluationTaskError("evaluation task must be an object")
        try:
            task = cls(
                schema_version=int(values.get("schema_version", 0)),
                task_id=str(values.get("task_id", "")),
                task_type=str(values.get("task_type", "")),
                task_category=str(values.get("task_category", "")),
                prompt=str(values.get("prompt", "")),
                source_id=str(values.get("source_id", "")),
                license_record_id=str(values.get("license_record_id", "")),
                content_hash=str(values.get("content_hash", "")),
                evaluation_version=str(values.get("evaluation_version", "")),
                split_id=str(values.get("split_id", "")),
                evaluation_only=bool(values.get("evaluation_only", False)),
                programming_language=values.get("programming_language"),
                expected_output=values.get("expected_output"),
                checker=str(values.get("checker", "manual_review")),
                metadata=dict(values.get("metadata", {})) if values.get("metadata") is not None else None,
            )
        except (TypeError, ValueError) as exc:
            raise EvaluationTaskError(str(exc)) from exc
        task.validate()
        return task

    def content_payload(self) -> dict[str, Any]:
        return {
            "task_type": self.task_type,
            "task_category": self.task_category,
            "prompt": self.prompt,
            "programming_language": self.programming_language,
            "expected_output": self.expected_output,
            "checker": self.checker,
            "metadata": self.metadata,
        }

    def content_text(self) -> str:
        return "\n\n".join((self.prompt, self.expected_output or ""))

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        return values

    def validate(self) -> None:
        if self.schema_version != EVALUATION_SCHEMA_VERSION:
            raise EvaluationTaskError(f"Unsupported evaluation schema version: {self.schema_version}")
        for field in (
            "task_id",
            "task_type",
            "task_category",
            "prompt",
            "source_id",
            "license_record_id",
            "content_hash",
            "evaluation_version",
            "split_id",
        ):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise EvaluationTaskError(f"{field} must be a non-empty string")
        if self.task_type not in EVALUATION_TASK_TYPES:
            raise EvaluationTaskError(f"Unknown evaluation task type: {self.task_type}")
        if self.task_category not in CODING_TASK_CATEGORIES:
            raise EvaluationTaskError(f"Unknown evaluation task category: {self.task_category}")
        if self.checker not in EVALUATION_CHECKERS:
            raise EvaluationTaskError(f"Unknown evaluation checker: {self.checker}")
        if self.programming_language is not None and self.programming_language not in PROGRAMMING_LANGUAGES:
            raise EvaluationTaskError(f"Unknown evaluation programming language: {self.programming_language}")
        if not self.evaluation_only:
            raise EvaluationTaskError("evaluation tasks must be marked evaluation_only")
        if self.split_id not in {"validation", "development", "test", "evaluation"}:
            raise EvaluationTaskError("evaluation tasks cannot use the train split")
        if len(self.content_hash) != 64 or any(char not in "0123456789abcdef" for char in self.content_hash.lower()):
            raise EvaluationTaskError("content_hash must be a SHA-256 hexadecimal digest")
        expected_hash = hashlib.sha256(_canonical_content(self.content_payload()).encode("utf-8")).hexdigest()
        if self.content_hash != expected_hash:
            raise EvaluationTaskError(f"content_hash does not match evaluation task {self.task_id!r}")
        if self.checker in {"exact_match", "contains"} and self.expected_output is None:
            raise EvaluationTaskError(f"{self.checker} requires expected_output")


@dataclass(frozen=True)
class EvaluationResult:
    task_id: str
    task_type: str
    prompt: str
    generated_output: str
    checker: str
    passed: bool
    failure_category: str | None
    elapsed_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationRun:
    schema_version: int
    evaluation_version: str
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    model_config: dict[str, Any]
    parameter_count: int
    tokenizer_version: str
    tokenizer_artifact_id: str
    decoding: dict[str, Any]
    device: str
    torch_version: str
    results: tuple[EvaluationResult, ...]
    capability_claim: str

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["results"] = [result.to_dict() for result in self.results]
        values["summary"] = {
            "task_count": len(self.results),
            "passed_count": sum(result.passed for result in self.results),
            "failed_count": sum(not result.passed for result in self.results),
            "failure_categories": {
                category: sum(result.failure_category == category for result in self.results)
                for category in sorted({result.failure_category for result in self.results if result.failure_category})
            },
        }
        return values


@dataclass(frozen=True)
class LeakageFinding:
    evaluation_task_id: str
    training_id: str
    leakage_type: str
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakageReport:
    passed: bool
    findings: tuple[LeakageFinding, ...]
    near_duplicate_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def validate_evaluation_tasks(
    tasks: Iterable[EvaluationTask],
    manifest: DatasetManifest,
    *,
    expected_split: str | None = None,
) -> tuple[EvaluationTask, ...]:
    """Validate evaluation provenance without treating it as training approval."""

    manifest.validate(require_approved=False)
    licenses = {item.record_id: item for item in manifest.license_records}
    validated: list[EvaluationTask] = []
    ids: set[str] = set()
    hashes: set[str] = set()
    for task in tasks:
        task.validate()
        if expected_split is not None and task.split_id != expected_split:
            raise EvaluationTaskError(f"Task {task.task_id!r} is not in expected split {expected_split!r}")
        if task.task_id in ids:
            raise EvaluationTaskError(f"Duplicate evaluation task ID: {task.task_id}")
        if task.content_hash in hashes:
            raise EvaluationTaskError(f"Duplicate evaluation task content: {task.task_id}")
        source = manifest.source(task.source_id)
        license_record = licenses.get(task.license_record_id)
        if license_record is None or source.license_record_id != task.license_record_id:
            raise EvaluationTaskError(f"Evaluation task {task.task_id!r} has invalid license provenance")
        if license_record.review_status != "approved":
            raise EvaluationTaskError(f"Evaluation task {task.task_id!r} has an unreviewed license")
        ids.add(task.task_id)
        hashes.add(task.content_hash)
        validated.append(task)
    if not validated:
        raise EvaluationTaskError("Evaluation set must contain at least one task")
    return tuple(validated)


def _content_for_leakage(value: Any) -> tuple[str, str]:
    if hasattr(value, "content_text") and hasattr(value, "sample_id"):
        return str(value.sample_id), str(value.content_text())
    if hasattr(value, "content_text") and hasattr(value, "task_id"):
        return str(value.task_id), str(value.content_text())
    if hasattr(value, "text") and hasattr(value, "sample_id"):
        return str(value.sample_id), str(value.text)
    if isinstance(value, Mapping):
        identity = str(value.get("sample_id", value.get("task_id", "<unknown>")))
        content = "\n\n".join(
            str(value.get(key, "")) for key in ("instruction", "prompt", "input_context", "code", "expected_output")
        )
        return identity, content
    raise TypeError(f"Unsupported leakage record type: {type(value)!r}")


def assert_evaluation_separation(
    training_records: Iterable[Any],
    evaluation_tasks: Iterable[EvaluationTask],
    *,
    near_duplicate_threshold: float = 0.92,
) -> LeakageReport:
    """Find exact or near duplicate training/evaluation content."""

    if not 0.0 < near_duplicate_threshold <= 1.0:
        raise ValueError("near_duplicate_threshold must be in (0, 1]")
    training = [_content_for_leakage(item) for item in training_records]
    findings: list[LeakageFinding] = []
    for task in evaluation_tasks:
        task_text = task.content_text()
        task_hash = hashlib.sha256(task_text.encode("utf-8")).hexdigest()
        for training_id, training_text in training:
            training_hash = hashlib.sha256(training_text.encode("utf-8")).hexdigest()
            if task_hash == training_hash:
                findings.append(LeakageFinding(task.task_id, training_id, "exact", 1.0))
                continue
            similarity = SequenceMatcher(None, task_text, training_text, autojunk=False).ratio()
            if similarity >= near_duplicate_threshold:
                findings.append(LeakageFinding(task.task_id, training_id, "near", similarity))
    return LeakageReport(not findings, tuple(findings), near_duplicate_threshold)


def _score_output(task: EvaluationTask, output: str) -> tuple[bool, str | None]:
    if not output.strip():
        return False, "empty_output"
    if task.checker == "non_empty":
        return True, None
    if task.checker == "manual_review":
        return False, "manual_review_required"
    if task.checker == "exact_match":
        return (
            (True, None)
            if output.strip() == str(task.expected_output).strip()
            else (False, "incorrect_output")
        )
    if task.checker == "contains":
        return (
            (True, None)
            if str(task.expected_output) in output
            else (False, "expected_content_missing")
        )
    if task.checker == "python_syntax":
        try:
            ast.parse(output)
        except SyntaxError:
            return False, "syntax_error"
        return True, None
    raise EvaluationTaskError(f"Unsupported checker: {task.checker}")


def run_evaluation(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    tasks: Sequence[EvaluationTask],
    *,
    checkpoint_path: str | Path,
    decoding: Mapping[str, Any] | None = None,
) -> EvaluationRun:
    """Run deterministic generation and record every prompt and failure."""

    decode = {
        "max_new_tokens": 16,
        "temperature": 0.0,
        "top_k": None,
        "repetition_penalty": 1.0,
        "add_bos_token": False,
    }
    if decoding:
        decode.update(dict(decoding))
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = next(model.parameters()).device
    results: list[EvaluationResult] = []
    for task in tasks:
        started = time.perf_counter()
        try:
            output = generate_text(
                model,
                tokenizer,
                task.prompt,
                max_new_tokens=int(decode["max_new_tokens"]),
                temperature=float(decode["temperature"]),
                top_k=decode.get("top_k"),
                repetition_penalty=float(decode.get("repetition_penalty", 1.0)),
                add_bos_token=bool(decode.get("add_bos_token", False)),
            )
            completion = output[len(task.prompt) :] if output.startswith(task.prompt) else output
            passed, failure = _score_output(task, completion)
        except Exception as exc:  # record an evaluation failure instead of losing the run
            output = ""
            passed = False
            failure = f"evaluation_error:{type(exc).__name__}"
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        results.append(
            EvaluationResult(
                task_id=task.task_id,
                task_type=task.task_type,
                prompt=task.prompt,
                generated_output=output,
                checker=task.checker,
                passed=passed,
                failure_category=failure,
                elapsed_seconds=time.perf_counter() - started,
            )
        )
    return EvaluationRun(
        schema_version=EVALUATION_SCHEMA_VERSION,
        evaluation_version=tasks[0].evaluation_version if tasks else "",
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=file_sha256(checkpoint),
        checkpoint_size_bytes=checkpoint.stat().st_size,
        model_config=model.config.to_dict(),
        parameter_count=model.parameter_count(),
        tokenizer_version=tokenizer.config.version,
        tokenizer_artifact_id=tokenizer_artifact_id(tokenizer),
        decoding=decode,
        device=str(device),
        torch_version=torch.__version__,
        results=tuple(results),
        capability_claim="none; original synthetic evaluation fixture only",
    )
