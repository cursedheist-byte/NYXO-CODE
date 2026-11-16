"""Training preflight, approval gates, execution, and live run status."""

from __future__ import annotations

import hashlib
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any

import torch

from src.model import DecoderOnlyTransformer, ModelConfig
from src.model.checkpoint import tokenizer_artifact_id
from src.training import run_training
from src.training.config import Phase4TrainingConfig, resolve_device
from src.training.data import DatasetManifest, SplitAssignment
from src.training.data.manifest import manifest_hash
from src.training.pipeline import TrainingRunResult

from ..config import get_settings
from ..db import SessionLocal
from ..models import Approval, Checkpoint, Job, TrainingRun, utcnow
from .checkpoint_service import register_run_checkpoints, resume_metadata
from .dataset_service import get_dataset
from .events import log_event
from .jobs import JobCancelled, JobContext, get_runner
from .monitor import hardware_snapshot
from .tokenizer_service import load_tokenizer

OBJECTIVES = {
    "causal_pretraining": "Causal next-token prediction on the approved repository dataset.",
    "coding_focused": "Causal prediction weighted toward the included code categories.",
    "software_engineering_focused": "Causal prediction over code, tests, manifests, and documentation.",
    "instruction_fine_tuning": (
        "Requires explicit instruction/response pairs. Repository code does not contain them, so "
        "this objective cannot be started from a repository dataset."
    ),
}

BLOCKED_OBJECTIVES = {"instruction_fine_tuning"}

MODEL_CONFIG_DIRECTORY = "configs/model"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def list_model_configs() -> list[dict[str, Any]]:
    settings = get_settings()
    directory = settings.resolve(MODEL_CONFIG_DIRECTORY)
    results: list[dict[str, Any]] = []
    if not directory.is_dir():
        return results
    for path in sorted(directory.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            config = ModelConfig.from_dict(raw)
        except (OSError, ValueError, TypeError) as exc:
            results.append(
                {
                    "file": path.name,
                    "path": str(path.relative_to(settings.nyxo_root)).replace("\\", "/"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        results.append(
            {
                "file": path.name,
                "path": str(path.relative_to(settings.nyxo_root)).replace("\\", "/"),
                "config": config.to_dict(),
                "name": path.stem,
            }
        )
    return results


def _load_model_config(path: str) -> tuple[ModelConfig, dict[str, Any]]:
    settings = get_settings()
    resolved = settings.resolve(path)
    try:
        resolved.relative_to(settings.nyxo_root)
    except ValueError as exc:
        raise ValueError("Model configuration must live inside the NYXO project") from exc
    if not resolved.is_file():
        raise FileNotFoundError(f"Model configuration not found: {path}")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    return ModelConfig.from_dict(raw), raw


def _dataset_provenance(dataset) -> dict[str, Any]:
    manifest = DatasetManifest.load(dataset.manifest_path)
    settings = get_settings()
    manifest.verify_sources(settings.workspace_dir)
    return {
        "label": dataset.label,
        "status": dataset.status,
        "records": dataset.records,
        "tokens": dataset.tokens,
        "splits": {
            "train": dataset.train_count,
            "validation": dataset.validation_count,
            "test": dataset.test_count,
        },
        "content_hash": dataset.content_hash,
        "manifest_id": manifest.manifest_id,
        "manifest_hash": manifest_hash(manifest),
        "preprocessing_version": manifest.preprocessing_version,
        "owner_approval_reference": manifest.owner_approval_reference,
        "licenses": [record.to_dict() for record in manifest.license_records],
        "sources": [
            {
                "source_id": source.source_id,
                "name": source.source_name,
                "version": source.snapshot_or_version,
                "license_record_id": source.license_record_id,
                "approval_reference": source.owner_approval_reference,
            }
            for source in manifest.sources
        ],
    }


def normalize_training_request(payload: dict[str, Any]) -> dict[str, Any]:
    name = str(payload.get("name") or "").strip()
    if not name:
        raise ValueError("A run name is required")
    objective = str(payload.get("objective") or "causal_pretraining")
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown training objective: {objective}")
    dataset_id = str(payload.get("dataset_id") or "").strip()
    if not dataset_id:
        raise ValueError("Select a frozen dataset")
    model_config_path = str(payload.get("model_config_path") or "").strip()
    if not model_config_path:
        raise ValueError("Select a model configuration")
    tokenizer_artifact = str(
        payload.get("tokenizer_artifact")
        or get_settings().training.default_tokenizer_artifact
    ).strip()
    training_values = dict(payload.get("training") or {})
    allowed = set(Phase4TrainingConfig.__dataclass_fields__)
    unknown = set(training_values) - allowed
    if unknown:
        raise ValueError(f"Unknown training fields: {', '.join(sorted(unknown))}")
    resume_from = str(payload.get("resume_from") or "").strip() or None
    return {
        "name": name,
        "objective": objective,
        "dataset_id": dataset_id,
        "model_config_path": model_config_path,
        "tokenizer_artifact": tokenizer_artifact,
        "training": training_values,
        "resume_from": resume_from,
    }


def _checkpoint_manifest_metadata(manifest: DatasetManifest) -> dict[str, Any]:
    return {
        "manifest_id": manifest.manifest_id,
        "dataset_version": manifest.dataset_version,
        "manifest_hash": manifest_hash(manifest),
    }


def training_preflight(payload: dict[str, Any]) -> dict[str, Any]:
    """Build the complete, read-only configuration summary. Never starts training."""

    settings = get_settings()
    request = normalize_training_request(payload)
    errors: list[str] = []
    warnings: list[str] = []

    if request["objective"] in BLOCKED_OBJECTIVES:
        errors.append(
            f"Objective '{request['objective']}' is blocked: {OBJECTIVES[request['objective']]}"
        )

    try:
        dataset = get_dataset(request["dataset_id"])
    except KeyError as exc:
        raise ValueError(str(exc)) from exc
    required_status = "frozen" if settings.training.require_frozen_dataset else None
    if required_status and dataset.status != "frozen":
        errors.append(
            f"Dataset {dataset.label} is '{dataset.status}'; training requires a frozen dataset"
        )
    if not dataset.manifest_path or not dataset.processed_path or not dataset.split_path:
        raise ValueError("Dataset artifacts are incomplete; rebuild the dataset")
    provenance = _dataset_provenance(dataset)
    manifest = DatasetManifest.load(dataset.manifest_path)
    split = SplitAssignment.load(dataset.split_path)

    try:
        model_template, raw_model_config = _load_model_config(request["model_config_path"])
    except (OSError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    try:
        tokenizer = load_tokenizer(request["tokenizer_artifact"])
    except (OSError, ValueError) as exc:
        raise ValueError(str(exc)) from exc

    try:
        resolved_model_config = model_template.resolve(
            tokenizer.vocab_size,
            tokenizer.special_token_id("<pad>"),
        )
    except ValueError as exc:
        raise ValueError(str(exc)) from exc

    try:
        training_config = Phase4TrainingConfig(**request["training"])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid training configuration: {exc}") from exc

    try:
        resolved_device = str(resolve_device(training_config.device))
    except RuntimeError as exc:
        errors.append(str(exc))
        resolved_device = training_config.device

    if dataset.max_sample_tokens > resolved_model_config.max_sequence_length:
        errors.append(
            f"Dataset maximum sample length {dataset.max_sample_tokens} exceeds model context "
            f"{resolved_model_config.max_sequence_length}"
        )
    if dataset.train_count < 1 or dataset.validation_count < 1:
        errors.append("Dataset must contain non-empty train and validation splits")
    if split.manifest_id != manifest.manifest_id:
        errors.append("Split assignment does not belong to the dataset manifest")

    with torch.device("cpu"):
        estimator = DecoderOnlyTransformer(resolved_model_config)
        parameter_count = estimator.parameter_count()
        del estimator

    batch_size = training_config.batch_size
    gradient_accumulation = training_config.gradient_accumulation_steps
    batches_per_epoch = math.ceil(dataset.train_count / batch_size)
    updates_per_epoch = math.ceil(batches_per_epoch / gradient_accumulation)
    planned_updates = updates_per_epoch * training_config.epochs

    resume = None
    resume_checkpoint = None
    if request["resume_from"]:
        try:
            resume = resume_metadata(request["resume_from"])
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"Resume checkpoint is not usable: {exc}")
        else:
            stored = resume["checkpoint_metadata"]
            checks = {
                "model configuration": stored.get("model_config") == resolved_model_config.to_dict(),
                "tokenizer version": stored.get("tokenizer_version") == tokenizer.config.version,
                "tokenizer artifact": stored.get("tokenizer_artifact_id")
                == tokenizer_artifact_id(tokenizer),
                "dataset manifest": stored.get("manifest") == _checkpoint_manifest_metadata(manifest),
                "preprocessing version": stored.get("preprocessing_version")
                == manifest.preprocessing_version,
                "split": stored.get("split_id") == split.split_id,
                "training configuration": stored.get("training_config")
                == training_config.to_dict(),
            }
            failures = [name for name, passed in checks.items() if not passed]
            if failures:
                errors.append(
                    "Resume checkpoint is incompatible on: " + ", ".join(failures)
                )
            resume_checkpoint = resume["checkpoint"]
            warnings.append(
                "Resuming reuses the exact stored training configuration; changing training "
                "fields would invalidate checkpoint compatibility."
            )

    hardware = hardware_snapshot()
    if not hardware["safety"]["safe"]:
        errors.append(
            "Resource safety gate is closed: " + "; ".join(hardware["safety"]["reasons"])
        )

    run_id = request["resume_from"] or "preflight"
    config_payload = {
        "name": request["name"],
        "objective": request["objective"],
        "dataset_id": dataset.id,
        "dataset_content_hash": dataset.content_hash,
        "manifest_id": manifest.manifest_id,
        "manifest_hash": provenance["manifest_hash"],
        "split_id": split.split_id,
        "model_config_path": request["model_config_path"],
        "model_config": resolved_model_config.to_dict(),
        "tokenizer_artifact": request["tokenizer_artifact"],
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "training": training_config.to_dict(),
        "resume_from": request["resume_from"],
        "resume_checkpoint": resume_checkpoint,
    }

    return {
        "approval_required": True,
        "starts_training": False,
        "config_hash": hashlib.sha256(_canonical(config_payload).encode("utf-8")).hexdigest(),
        "request": request,
        "run_id_placeholder": run_id,
        "objective": {
            "id": request["objective"],
            "description": OBJECTIVES[request["objective"]],
        },
        "dataset": provenance,
        "model": {
            "path": request["model_config_path"],
            "raw_config": raw_model_config,
            "resolved_config": resolved_model_config.to_dict(),
            "parameter_count": parameter_count,
            "initialization": "random",
            "pretrained_weights": False,
        },
        "tokenizer": {
            "artifact": request["tokenizer_artifact"],
            "vocab_size": tokenizer.vocab_size,
            "version": tokenizer.config.version,
            "artifact_id": tokenizer_artifact_id(tokenizer),
        },
        "training": training_config.to_dict(),
        "plan": {
            "device": resolved_device,
            "train_samples": dataset.train_count,
            "validation_samples": dataset.validation_count,
            "test_samples": dataset.test_count,
            "batches_per_epoch": batches_per_epoch,
            "updates_per_epoch": updates_per_epoch,
            "planned_updates": planned_updates,
            "dataset_tokens": dataset.tokens,
        },
        "resume": resume,
        "hardware": hardware,
        "checks": {
            "config_hash": hashlib.sha256(_canonical(config_payload).encode("utf-8")).hexdigest(),
        },
        "errors": errors,
        "warnings": warnings,
        "ready": not errors,
    }


def _dataset_artifact_paths(dataset) -> tuple[Path, Path]:
    return Path(dataset.processed_path), Path(dataset.split_path)


def create_training_run(
    payload: dict[str, Any],
    *,
    approved: bool,
    owner_approval_reference: str,
    preflight_hash: str,
) -> TrainingRun:
    if not approved:
        raise ValueError("Training requires explicit owner approval")
    reference = owner_approval_reference.strip()
    if not reference:
        raise ValueError("An owner approval reference is required before training")
    preflight = training_preflight(payload)
    if not preflight["ready"]:
        raise ValueError("Preflight failed: " + "; ".join(preflight["errors"]))
    if preflight_hash != preflight["config_hash"]:
        raise ValueError(
            "Configuration changed since preflight; review the updated summary and approve again"
        )
    request = preflight["request"]
    dataset = get_dataset(request["dataset_id"])
    settings = get_settings()
    run_id = uuid.uuid4().hex
    run_dir = settings.workspace_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with SessionLocal() as session:
        record = TrainingRun(
            id=run_id,
            name=request["name"],
            objective=request["objective"],
            status="queued",
            model_config_path=request["model_config_path"],
            model_config=preflight["model"]["resolved_config"],
            training_config=preflight["training"],
            dataset_id=dataset.id,
            tokenizer_artifact=request["tokenizer_artifact"],
            resume_from=(
                preflight["resume"]["checkpoint"]["path"] if preflight["resume"] else None
            ),
            resume_of=preflight["resume"]["resume_of"] if preflight["resume"] else None,
            run_dir=str(run_dir),
            approved_by=reference,
            approved_at=utcnow(),
            config_hash=preflight["config_hash"],
            started_at=None,
        )
        session.add(record)
        session.add(
            Approval(
                kind="training_start",
                subject_id=run_id,
                decision="approved",
                reference=reference,
                note=(
                    f"Owner approved training on {dataset.label}; dataset records "
                    f"{dataset.records}, tokens {dataset.tokens}"
                ),
            )
        )
        session.commit()

    job_id = get_runner().submit(
        "training",
        {"run_id": run_id, "dataset_id": dataset.id},
        lambda context: run_training_job(context, run_id),
    )
    with SessionLocal() as session:
        record = session.get(TrainingRun, run_id)
        if record is not None:
            record.job_id = job_id
            session.commit()
    log_event(
        "Training run approved and queued",
        source="training",
        run_id=run_id,
        details={
            "dataset_id": dataset.id,
            "objective": request["objective"],
            "config_hash": preflight["config_hash"],
            "approved_by": reference,
        },
    )
    return get_run(run_id)


def get_run(run_id: str) -> TrainingRun:
    with SessionLocal() as session:
        record = session.get(TrainingRun, run_id)
        if record is None:
            raise KeyError(f"Unknown training run: {run_id}")
        session.expunge(record)
        return record


def _read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records[-limit:] if limit else records


def _sync_run_progress(
    run_id: str,
    run_dir: Path,
    planned_updates: int,
    job_id: str | None,
) -> None:
    metrics = _read_jsonl(run_dir / "metrics.jsonl", limit=1)
    validation = [
        event
        for event in _read_jsonl(run_dir / "events.jsonl", limit=200)
        if event.get("event") == "validation"
    ]
    last = metrics[0] if metrics else None
    with SessionLocal() as session:
        run = session.get(TrainingRun, run_id)
        if run is not None and last is not None:
            run.current_step = int(last.get("step") or 0)
            run.tokens_seen = int(last.get("tokens_processed") or 0)
            run.latest_loss = float(last["train_loss"]) if last.get("train_loss") is not None else None
            throughput = last.get("throughput_tokens_per_second")
            run.throughput = float(throughput) if throughput is not None else None
            if validation:
                value = validation[-1].get("validation_loss")
                run.latest_val_loss = float(value) if value is not None else None
        if job_id is not None and run is not None and planned_updates > 0:
            job = session.get(Job, job_id)
            if job is not None and job.status == "running":
                job.progress = min(99.0, run.current_step / planned_updates * 100.0)
                job.message = (
                    f"Training step {run.current_step}/{planned_updates}"
                    if run.current_step
                    else "Training"
                )
        session.commit()


def _run_row_update(run_id: str, **values: Any) -> None:
    with SessionLocal() as session:
        run = session.get(TrainingRun, run_id)
        if run is not None:
            for key, value in values.items():
                setattr(run, key, value)
            session.commit()


def run_training_job(context: JobContext, run_id: str) -> dict[str, Any]:
    settings = get_settings()
    run = get_run(run_id)
    dataset = get_dataset(run.dataset_id)
    if dataset.status not in {"frozen", "ready"}:
        raise ValueError(f"Dataset {dataset.label} is not usable for training (status {dataset.status})")
    if not dataset.manifest_path or not dataset.processed_path or not dataset.split_path:
        raise ValueError("Dataset artifacts are missing")
    manifest = DatasetManifest.load(dataset.manifest_path)
    split = SplitAssignment.load(dataset.split_path)
    processed_path, _split_path = _dataset_artifact_paths(dataset)
    tokenizer = load_tokenizer(run.tokenizer_artifact)
    model_config = ModelConfig.from_dict(run.model_config)
    training_config = Phase4TrainingConfig(**run.training_config)
    run_dir = Path(run.run_dir or (settings.workspace_dir / "runs" / run_id))

    planned_updates = math.ceil(
        math.ceil(dataset.train_count / training_config.batch_size)
        / training_config.gradient_accumulation_steps
    ) * training_config.epochs

    stop_state: dict[str, str | None] = {"reason": None}
    last_poll = {"at": time.monotonic()}

    def should_stop() -> bool:
        if context.cancel_event.is_set():
            stop_state["reason"] = "Cancelled by owner"
            return True
        now = time.monotonic()
        if now - last_poll["at"] >= settings.training.monitor_interval_seconds:
            last_poll["at"] = now
            _sync_run_progress(run_id, run_dir, planned_updates, run.job_id)
            snapshot = hardware_snapshot()
            if not snapshot["safety"]["safe"]:
                stop_state["reason"] = "Resource safety stop: " + "; ".join(
                    snapshot["safety"]["reasons"]
                )
                return True
        return False

    _run_row_update(run_id, status="running", started_at=utcnow(), error=None)
    log_event(
        "Training started",
        source="training",
        run_id=run_id,
        details={
            "dataset_id": dataset.id,
            "device": training_config.device,
            "planned_updates": planned_updates,
            "objective": run.objective,
        },
    )
    try:
        result: TrainingRunResult = run_training(
            manifest=manifest,
            processed_path=processed_path,
            split_assignment=split,
            tokenizer=tokenizer,
            model_config=model_config,
            run_dir=run_dir,
            config=training_config,
            project_root=settings.workspace_dir,
            run_id=run_id,
            resume_from=run.resume_from,
            should_stop=should_stop,
        )
    except JobCancelled:
        _run_row_update(run_id, status="stopped", finished_at=utcnow())
        raise
    except Exception as exc:  # noqa: BLE001 - job boundary
        _run_row_update(
            run_id,
            status="failed",
            error=f"{type(exc).__name__}: {exc}"[:4000],
            finished_at=utcnow(),
        )
        log_event(
            "Training failed",
            source="training",
            level="error",
            run_id=run_id,
            details={"error": f"{type(exc).__name__}: {exc}"},
        )
        raise

    registered = register_run_checkpoints(run_id, run_dir)
    status = {
        "completed": "completed",
        "cancelled": "stopped",
        "interrupted": "stopped",
    }.get(result.status, result.status)
    stop_reason = stop_state["reason"]
    if status == "stopped" and not stop_reason:
        stop_reason = "Training stopped before completion"
    latest_train = result.train_loss_history[-1] if result.train_loss_history else None
    latest_validation = result.validation_loss_history[-1] if result.validation_loss_history else None
    throughput = None
    metrics = _read_jsonl(run_dir / "metrics.jsonl", limit=1)
    if metrics and metrics[0].get("throughput_tokens_per_second") is not None:
        throughput = float(metrics[0]["throughput_tokens_per_second"])
    _run_row_update(
        run_id,
        status=status,
        current_step=result.global_step,
        tokens_seen=result.tokens_seen,
        latest_loss=float(latest_train["train_loss"]) if latest_train else None,
        latest_val_loss=float(latest_validation["validation_loss"]) if latest_validation else None,
        throughput=throughput,
        finished_at=utcnow(),
        error=result.error,
        stop_reason=stop_reason,
    )
    log_event(
        "Training finished",
        source="training",
        run_id=run_id,
        level="info" if status == "completed" else "warning",
        details={
            "status": status,
            "global_step": result.global_step,
            "tokens_seen": result.tokens_seen,
            "checkpoints": [checkpoint.path for checkpoint in registered],
            "stop_reason": stop_reason,
        },
    )
    return {
        "run_id": run_id,
        "status": status,
        "global_step": result.global_step,
        "tokens_seen": result.tokens_seen,
        "checkpoints": [checkpoint.path for checkpoint in registered],
        "run_dir": str(run_dir),
    }


def request_stop(run_id: str, *, reason: str = "Stopped by owner") -> dict[str, Any]:
    run = get_run(run_id)
    if run.status not in {"queued", "running", "stopping"}:
        raise ValueError(f"Run {run_id} is not active (status {run.status})")
    cancelled = get_runner().cancel(run.job_id) if run.job_id else False
    _run_row_update(run_id, status="stopping", stop_reason=reason[:2000])
    if not cancelled and run.status == "queued":
        _run_row_update(run_id, status="stopped", finished_at=utcnow())
    log_event(
        "Training stop requested",
        source="training",
        level="warning",
        run_id=run_id,
        details={"reason": reason},
    )
    return run_status(run_id)


def run_status(run_id: str) -> dict[str, Any]:
    settings = get_settings()
    run = get_run(run_id)
    run_dir = Path(run.run_dir) if run.run_dir else None
    metrics: list[dict[str, Any]] = []
    validations: list[dict[str, Any]] = []
    summary: dict[str, Any] | None = None
    if run_dir is not None:
        metrics = _read_jsonl(run_dir / "metrics.jsonl", limit=120)
        validations = [
            event
            for event in _read_jsonl(run_dir / "events.jsonl", limit=400)
            if event.get("event") == "validation"
        ][-30:]
        summary_path = run_dir / "run_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with SessionLocal() as session:
        checkpoint_rows = (
            session.query(Checkpoint)
            .filter(Checkpoint.run_id == run_id)
            .order_by(Checkpoint.created_at.desc())
            .all()
        )
        checkpoints = [
            {
                "id": row.id,
                "path": row.path,
                "step": row.step,
                "verified": row.verified,
                "promoted": row.promoted,
                "created_at": row.created_at,
            }
            for row in checkpoint_rows
        ]
    planned_updates = None
    eta_seconds = None
    try:
        dataset_row = get_dataset(run.dataset_id)
        config = Phase4TrainingConfig(**run.training_config)
        planned_updates = math.ceil(
            math.ceil(dataset_row.train_count / config.batch_size)
            / config.gradient_accumulation_steps
        ) * config.epochs
        if (
            run.status == "running"
            and run.current_step > 0
            and run.throughput
            and planned_updates > run.current_step
        ):
            steps_per_second = run.throughput / max(
                dataset_row.tokens / max(dataset_row.train_count, 1) * config.batch_size,
                1.0,
            )
            if steps_per_second > 0:
                eta_seconds = round((planned_updates - run.current_step) / steps_per_second, 1)
    except (KeyError, ValueError, TypeError):
        planned_updates = None
        eta_seconds = None
    return {
        "run": {
            "id": run.id,
            "name": run.name,
            "objective": run.objective,
            "status": run.status,
            "dataset_id": run.dataset_id,
            "model_config": run.model_config,
            "training_config": run.training_config,
            "tokenizer_artifact": run.tokenizer_artifact,
            "resume_from": run.resume_from,
            "resume_of": run.resume_of,
            "approved_by": run.approved_by,
            "approved_at": run.approved_at,
            "config_hash": run.config_hash,
            "current_step": run.current_step,
            "tokens_seen": run.tokens_seen,
            "latest_loss": run.latest_loss,
            "latest_val_loss": run.latest_val_loss,
            "throughput": run.throughput,
            "started_at": run.started_at,
            "finished_at": run.finished_at,
            "error": run.error,
            "stop_reason": run.stop_reason,
            "run_dir": run.run_dir,
        },
        "planned_updates": planned_updates,
        "eta_seconds": eta_seconds,
        "eta_note": (
            "ETA is a rough estimate from the most recent measured throughput"
            if eta_seconds is not None
            else "ETA unavailable until the run reports reliable throughput"
        ),
        "metrics": metrics,
        "validations": validations,
        "summary": summary,
        "checkpoints": checkpoints,
        "hardware": hardware_snapshot(),
        "monitor_interval_seconds": settings.training.monitor_interval_seconds,
    }


def list_runs() -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = session.query(TrainingRun).order_by(TrainingRun.started_at.desc().nullslast()).all()
        return [
            {
                "id": row.id,
                "name": row.name,
                "objective": row.objective,
                "status": row.status,
                "dataset_id": row.dataset_id,
                "current_step": row.current_step,
                "tokens_seen": row.tokens_seen,
                "latest_loss": row.latest_loss,
                "latest_val_loss": row.latest_val_loss,
                "throughput": row.throughput,
                "started_at": row.started_at,
                "finished_at": row.finished_at,
                "stop_reason": row.stop_reason,
                "error": row.error,
            }
            for row in rows
        ]