"""Fixed-fixture evaluation with explicit thresholds and owner approval."""

from __future__ import annotations

import ast
import hashlib
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from src.model import DecoderOnlyTransformer, ModelConfig, generate_text, load_checkpoint
from src.training.data import iter_prepared_samples

from ..config import get_settings
from ..db import SessionLocal
from ..models import Approval, Evaluation, TrainingRun, utcnow
from .checkpoint_service import get_checkpoint
from .dataset_service import get_dataset
from .events import log_event
from .jobs import JobCancelled, JobContext, get_runner
from .tokenizer_service import load_tokenizer

FIXTURE_CATEGORIES = (
    "code_completion",
    "function_generation",
    "instruction_understanding",
    "code_explanation",
    "debugging",
    "refactoring",
    "syntax_correctness",
    "unit_test_pass_rate",
    "multi_file_project_understanding",
)

SYNTAX_LANGUAGES = {"python"}

DEFAULT_THRESHOLDS = {
    "max_loss_regression": 0.02,
    "min_syntax_rate": 0.80,
    "min_exact_match_rate": 0.0,
}


def fixtures_directory() -> Path:
    return get_settings().resolve(get_settings().evaluation.fixtures_dir)


def list_fixture_sets() -> list[dict[str, Any]]:
    directory = fixtures_directory()
    results: list[dict[str, Any]] = []
    if not directory.is_dir():
        return results
    for path in sorted(directory.glob("*.jsonl")):
        count = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        results.append(
            {
                "name": path.stem,
                "file": path.name,
                "fixtures": count,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return results


def _load_fixtures(fixture_set: str) -> tuple[list[dict[str, Any]], str]:
    directory = fixtures_directory()
    path = directory / f"{fixture_set}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Fixture set not found: {fixture_set}")
    fixtures: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Fixture {fixture_set} line {line_number} is invalid JSON") from exc
        category = record.get("category")
        if category not in FIXTURE_CATEGORIES:
            raise ValueError(
                f"Fixture {fixture_set} line {line_number} has unsupported category {category!r}"
            )
        prompt = record.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Fixture {fixture_set} line {line_number} has no prompt")
        record.setdefault("id", f"{fixture_set}:{line_number:03d}")
        if not isinstance(record.get("expected"), str):
            record["expected"] = ""
        fixtures.append(record)
        if len(fixtures) >= 200:
            break
    if not fixtures:
        raise ValueError(f"Fixture set {fixture_set} is empty")
    return fixtures, hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize(text: str) -> str:
    return " ".join(text.split())


def create_evaluation(
    *,
    checkpoint_id: str,
    fixture_set: str = "core_v1",
    tokenizer_artifact: str | None = None,
    baseline_evaluation_id: str | None = None,
) -> Evaluation:
    checkpoint = get_checkpoint(checkpoint_id)
    if not checkpoint.verified:
        raise ValueError("Verify the checkpoint before evaluating it")
    _fixtures, fixture_hash = _load_fixtures(fixture_set)
    with SessionLocal() as session:
        run = session.get(TrainingRun, checkpoint.run_id) if checkpoint.run_id else None
        artifact = tokenizer_artifact or (run.tokenizer_artifact if run else None)
        if not artifact:
            raise ValueError(
                "No tokenizer artifact is associated with this checkpoint; supply one explicitly"
            )
        if baseline_evaluation_id:
            baseline = session.get(Evaluation, baseline_evaluation_id)
            if baseline is None or baseline.status != "completed":
                raise ValueError("Baseline evaluation must exist and be completed")
        evaluation_id = uuid.uuid4().hex
        session.add(
            Evaluation(
                id=evaluation_id,
                checkpoint_id=checkpoint.id,
                checkpoint_path=checkpoint.path,
                fixture_set=fixture_set,
                status="queued",
                results={
                    "fixture_set_sha256": fixture_hash,
                    "tokenizer_artifact": artifact,
                },
                baseline_evaluation_id=baseline_evaluation_id,
            )
        )
        session.commit()
    job_id = get_runner().submit(
        "evaluation",
        {"evaluation_id": evaluation_id, "checkpoint_id": checkpoint.id},
        lambda context: run_evaluation_job(context, evaluation_id),
    )
    log_event(
        "Evaluation queued",
        source="evaluation",
        details={
            "evaluation_id": evaluation_id,
            "checkpoint_id": checkpoint.id,
            "fixture_set": fixture_set,
            "job_id": job_id,
        },
    )
    return get_evaluation(evaluation_id)


def get_evaluation(evaluation_id: str) -> Evaluation:
    with SessionLocal() as session:
        record = session.get(Evaluation, evaluation_id)
        if record is None:
            raise KeyError(f"Unknown evaluation: {evaluation_id}")
        session.expunge(record)
        return record


def _fixture_contamination(dataset_id: str | None, fixtures: list[dict[str, Any]]) -> dict[str, Any]:
    if not dataset_id:
        return {"checked": False, "reason": "checkpoint is not linked to a studio training run"}
    try:
        dataset = get_dataset(dataset_id)
    except KeyError:
        return {"checked": False, "reason": "dataset record is missing"}
    fixture_hashes = {
        hashlib.sha256(
            (str(fixture.get("prompt", "")) + "\n" + str(fixture.get("expected", ""))).strip().encode("utf-8")
        ).hexdigest()
        for fixture in fixtures
    }
    overlaps: list[str] = []
    scanned = 0
    if dataset.processed_path and Path(dataset.processed_path).is_file():
        for sample in iter_prepared_samples(dataset.processed_path):
            scanned += 1
            if hashlib.sha256(sample.text.encode("utf-8")).hexdigest() in fixture_hashes:
                overlaps.append(sample.sample_id)
            if scanned >= 200_000:
                break
    return {
        "checked": True,
        "dataset_id": dataset.id,
        "samples_scanned": scanned,
        "overlapping_samples": overlaps,
        "clean": not overlaps,
    }


def _syntax_valid(text: str, language: str) -> bool | None:
    if language not in SYNTAX_LANGUAGES:
        return None
    try:
        ast.parse(text)
    except SyntaxError:
        return False
    return True


def run_evaluation_job(context: JobContext, evaluation_id: str) -> dict[str, Any]:
    try:
        return _run_evaluation_job(context, evaluation_id)
    except JobCancelled:
        _fail_evaluation(evaluation_id, "Evaluation cancelled by owner", status="cancelled")
        raise
    except Exception as exc:  # noqa: BLE001 - job boundary
        _fail_evaluation(evaluation_id, f"{type(exc).__name__}: {exc}", status="failed")
        raise


def _fail_evaluation(evaluation_id: str, message: str, *, status: str) -> None:
    with SessionLocal() as session:
        record = session.get(Evaluation, evaluation_id)
        if record is not None:
            record.status = status
            record.error = message[:4000]
            record.completed_at = utcnow()
            session.commit()
    log_event(
        "Evaluation did not complete",
        source="evaluation",
        level="error",
        details={"evaluation_id": evaluation_id, "status": status, "error": message[:2000]},
    )


def _run_evaluation_job(context: JobContext, evaluation_id: str) -> dict[str, Any]:
    settings = get_settings()
    evaluation = get_evaluation(evaluation_id)
    fixtures, fixture_hash = _load_fixtures(evaluation.fixture_set)
    checkpoint = get_checkpoint(evaluation.checkpoint_id or "")
    tokenizer_artifact = str(evaluation.results.get("tokenizer_artifact"))
    tokenizer = load_tokenizer(tokenizer_artifact)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with SessionLocal() as session:
        record = session.get(Evaluation, evaluation_id)
        if record is not None:
            record.status = "running"
            session.commit()
        run = session.get(TrainingRun, checkpoint.run_id) if checkpoint.run_id else None
        dataset_id = run.dataset_id if run else None

    context.progress(10.0, "Loading checkpoint into a fresh model")
    payload = torch.load(checkpoint.path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata") or {}
    model_config = ModelConfig.from_dict(metadata["model_config"])
    model = DecoderOnlyTransformer(model_config)
    load_checkpoint(checkpoint.path, model, tokenizer)
    model.to(device)
    model.eval()
    started = time.perf_counter()

    max_sequence_length = model.config.max_sequence_length
    pad_token_id = tokenizer.special_token_id("<pad>")
    per_fixture: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "fixtures": 0,
            "losses": [],
            "exact_matches": 0,
            "prefix_matches": 0,
            "syntax_checked": 0,
            "syntax_valid": 0,
        }
    )
    for index, fixture in enumerate(fixtures):
        if index % 5 == 0:
            context.check_cancelled()
            context.progress(10.0 + index / len(fixtures) * 80.0, f"Evaluating {fixture['id']}")
        category = str(fixture["category"])
        language = str(fixture.get("language") or "text")
        prompt = str(fixture["prompt"])
        expected = str(fixture.get("expected") or "")
        entry: dict[str, Any] = {
            "id": fixture["id"],
            "category": category,
            "language": language,
        }
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            entry["error"] = "empty_prompt"
            per_fixture.append(entry)
            continue
        if len(prompt_ids) + settings.evaluation.max_new_tokens > max_sequence_length:
            entry["error"] = "prompt_exceeds_context"
            per_fixture.append(entry)
            continue
        combined_ids = tokenizer.encode(prompt + "\n" + expected, add_special_tokens=True)
        if 2 <= len(combined_ids) <= max_sequence_length:
            input_ids = torch.tensor([combined_ids[:-1]], dtype=torch.long, device=device)
            targets = torch.tensor([combined_ids[1:]], dtype=torch.long, device=device)
            with torch.no_grad():
                output = model(input_ids, targets=targets)
            assert output.loss is not None
            entry["loss"] = round(float(output.loss.item()), 6)
            entry["perplexity"] = round(float(torch.exp(output.loss).item()), 4)
            category_stats[category]["losses"].append(entry["loss"])
        else:
            entry["loss"] = None

        generated = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=settings.evaluation.max_new_tokens,
            temperature=0.0,
        )
        completion = generated[len(prompt) :] if generated.startswith(prompt) else generated
        normalized_completion = _normalize(completion)
        normalized_expected = _normalize(expected)
        exact = bool(normalized_expected) and normalized_completion == normalized_expected
        prefix = bool(normalized_expected) and normalized_expected.startswith(normalized_completion)
        syntax_source = (prompt + completion) if category in {
            "code_completion",
            "function_generation",
            "debugging",
            "refactoring",
            "syntax_correctness",
        } else completion
        syntax = _syntax_valid(syntax_source, language)
        entry.update(
            {
                "prompt_tokens": len(prompt_ids),
                "generated_text": generated,
                "completion": completion,
                "expected": expected,
                "exact_match": exact,
                "prefix_match": prefix,
                "syntax_valid": syntax,
                "executed": False,
            }
        )
        per_fixture.append(entry)
        stats = category_stats[category]
        stats["fixtures"] += 1
        stats["exact_matches"] += int(exact)
        stats["prefix_matches"] += int(prefix)
        if syntax is not None:
            stats["syntax_checked"] += 1
            stats["syntax_valid"] += int(syntax)

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    losses = [entry["loss"] for entry in per_fixture if entry.get("loss") is not None]
    overall_loss = sum(losses) / len(losses) if losses else None
    exact_matches = sum(1 for entry in per_fixture if entry.get("exact_match"))
    prefix_matches = sum(1 for entry in per_fixture if entry.get("prefix_match"))
    syntax_checked = sum(1 for entry in per_fixture if entry.get("syntax_valid") is not None)
    syntax_valid = sum(1 for entry in per_fixture if entry.get("syntax_valid") is True)
    categories = {
        category: {
            "fixtures": stats["fixtures"],
            "mean_loss": round(sum(stats["losses"]) / len(stats["losses"]), 6)
            if stats["losses"]
            else None,
            "exact_match_rate": rate(stats["exact_matches"], stats["fixtures"]),
            "prefix_match_rate": rate(stats["prefix_matches"], stats["fixtures"]),
            "syntax_rate": rate(stats["syntax_valid"], stats["syntax_checked"]),
        }
        for category, stats in sorted(category_stats.items())
    }

    baseline = None
    with SessionLocal() as session:
        query = (
            session.query(Evaluation)
            .filter(
                Evaluation.status == "completed",
                Evaluation.fixture_set == evaluation.fixture_set,
                Evaluation.id != evaluation_id,
            )
            .order_by(Evaluation.completed_at.desc())
        )
        if evaluation.baseline_evaluation_id:
            query = session.query(Evaluation).filter(
                Evaluation.id == evaluation.baseline_evaluation_id
            )
        baseline_row = query.first()
        if baseline_row is not None and baseline_row.results:
            baseline = {
                "id": baseline_row.id,
                "checkpoint_id": baseline_row.checkpoint_id,
                "validation_loss": baseline_row.results.get("validation_loss"),
                "exact_match_rate": baseline_row.results.get("exact_match_rate"),
                "syntax_rate": baseline_row.results.get("syntax_rate"),
            }

    thresholds = dict(DEFAULT_THRESHOLDS)
    thresholds["max_loss_regression"] = settings.evaluation.promotion_max_loss_regression
    loss_ok = True
    loss_detail = "no completed baseline for this fixture set"
    if baseline and baseline.get("validation_loss") and overall_loss is not None:
        allowed = baseline["validation_loss"] * (1.0 + thresholds["max_loss_regression"])
        loss_ok = overall_loss <= allowed
        loss_detail = f"validation loss {overall_loss:.6f} vs allowed {allowed:.6f}"
    syntax_rate = rate(syntax_valid, syntax_checked)
    syntax_ok = syntax_rate is not None and syntax_rate >= thresholds["min_syntax_rate"]
    exact_rate = rate(exact_matches, len(per_fixture))
    passed = bool(loss_ok and syntax_ok)

    baseline_delta: dict[str, float | None] = {}
    for key, current in (
        ("validation_loss", overall_loss),
        ("exact_match_rate", exact_rate),
        ("syntax_rate", syntax_rate),
    ):
        previous = (baseline or {}).get(key)
        baseline_delta[key] = (
            round(current - previous, 6)
            if previous is not None and current is not None
            else None
        )

    results = {
        "fixture_set": evaluation.fixture_set,
        "fixture_set_sha256": fixture_hash,
        "fixtures_total": len(fixtures),
        "fixtures_with_loss": len(losses),
        "validation_loss": round(overall_loss, 6) if overall_loss is not None else None,
        "perplexity": round(float(torch.exp(torch.tensor(overall_loss)).item()), 4)
        if overall_loss is not None
        else None,
        "exact_match_rate": exact_rate,
        "prefix_match_rate": rate(prefix_matches, len(per_fixture)),
        "syntax_rate": syntax_rate,
        "unit_test_pass_rate": None,
        "unit_test_pass_rate_reason": (
            "Generated code is not executed: no isolated, resource-limited sandbox is implemented"
        ),
        "categories": categories,
        "thresholds": {
            **thresholds,
            "loss_ok": loss_ok,
            "loss_detail": loss_detail,
            "syntax_ok": syntax_ok,
            "syntax_detail": f"syntax rate {syntax_rate} vs minimum {thresholds['min_syntax_rate']}",
            "passed": passed,
        },
        "baseline": baseline,
        "baseline_delta": baseline_delta,
        "checkpoint_metadata": {
            "model_config": metadata.get("model_config"),
            "model_parameter_count": metadata.get("model_parameter_count"),
            "tokenizer_version": metadata.get("tokenizer_version"),
            "training_config": metadata.get("training_config"),
            "state": metadata.get("state"),
        },
        "tokenizer_artifact": tokenizer_artifact,
        "device": str(device),
        "duration_seconds": round(time.perf_counter() - started, 3),
        "contamination": _fixture_contamination(dataset_id, fixtures),
        "execution": {
            "executed": False,
            "note": "No generated code was executed during this evaluation",
        },
        "fixtures": per_fixture,
    }

    with SessionLocal() as session:
        record = session.get(Evaluation, evaluation_id)
        if record is not None:
            record.status = "completed"
            record.results = results
            record.baseline_delta = results["baseline_delta"]
            record.completed_at = utcnow()
            session.commit()
    context.progress(100.0, "Evaluation completed")
    log_event(
        "Evaluation completed",
        source="evaluation",
        details={
            "evaluation_id": evaluation_id,
            "checkpoint_id": checkpoint.id,
            "validation_loss": results["validation_loss"],
            "exact_match_rate": exact_rate,
            "syntax_rate": syntax_rate,
            "passed": passed,
        },
    )
    return {
        "evaluation_id": evaluation_id,
        "validation_loss": results["validation_loss"],
        "exact_match_rate": exact_rate,
        "syntax_rate": syntax_rate,
        "passed": passed,
    }


def approve_evaluation(
    evaluation_id: str, *, reference: str, note: str | None = None
) -> Evaluation:
    if not reference.strip():
        raise ValueError("Approving an evaluation requires an owner approval reference")
    evaluation = get_evaluation(evaluation_id)
    if evaluation.status != "completed":
        raise ValueError(f"Only completed evaluations can be approved (status {evaluation.status})")
    thresholds = (evaluation.results or {}).get("thresholds") or {}
    if not thresholds.get("passed"):
        raise ValueError(
            "Evaluation did not pass its thresholds; approval cannot override measured results"
        )
    with SessionLocal() as session:
        record = session.get(Evaluation, evaluation_id)
        if record is not None:
            record.owner_approved = True
            session.add(
                Approval(
                    kind="evaluation",
                    subject_id=evaluation_id,
                    decision="approved",
                    reference=reference.strip(),
                    note=note,
                )
            )
            session.commit()
    log_event(
        "Evaluation approved by owner",
        source="evaluation",
        details={"evaluation_id": evaluation_id, "reference": reference},
    )
    return get_evaluation(evaluation_id)


def list_evaluations() -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = session.query(Evaluation).order_by(Evaluation.created_at.desc()).all()
        return [
            {
                "id": row.id,
                "checkpoint_id": row.checkpoint_id,
                "checkpoint_path": row.checkpoint_path,
                "fixture_set": row.fixture_set,
                "status": row.status,
                "owner_approved": row.owner_approved,
                "baseline_evaluation_id": row.baseline_evaluation_id,
                "validation_loss": (row.results or {}).get("validation_loss"),
                "exact_match_rate": (row.results or {}).get("exact_match_rate"),
                "syntax_rate": (row.results or {}).get("syntax_rate"),
                "passed": ((row.results or {}).get("thresholds") or {}).get("passed"),
                "created_at": row.created_at,
                "completed_at": row.completed_at,
                "error": row.error,
            }
            for row in rows
        ]