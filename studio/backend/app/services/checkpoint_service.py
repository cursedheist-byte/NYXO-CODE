"""Checkpoint inspection, verification, recovery metadata, and promotion gates."""

from __future__ import annotations

import hashlib
import uuid
from pathlib import Path
from typing import Any

import torch

from src.training.checkpointing import TrainingCheckpointManager

from ..config import get_settings
from ..db import SessionLocal
from ..models import Approval, Checkpoint, Evaluation, TrainingRun, utcnow
from .events import log_event


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manager_for(path: Path) -> TrainingCheckpointManager:
    return TrainingCheckpointManager(
        path.parent,
        protected_paths=tuple(
            get_settings().resolve(item) for item in get_settings().training.protected_checkpoints
        ),
    )


def _metadata_summary(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing metadata")
    return {
        key: metadata.get(key)
        for key in (
            "checkpoint_schema_version",
            "checkpoint_type",
            "created_at_utc",
            "framework_version",
            "run_id",
            "model_config",
            "model_parameter_count",
            "tokenizer_version",
            "tokenizer_artifact_id",
            "tokenizer_vocab_size",
            "manifest",
            "preprocessing_version",
            "split_id",
            "training_config",
            "state",
        )
    }


def _serialize(checkpoint: Checkpoint, *, include_metadata: bool = True) -> dict[str, Any]:
    payload = {
        "id": checkpoint.id,
        "run_id": checkpoint.run_id,
        "path": checkpoint.path,
        "step": checkpoint.step,
        "sha256": checkpoint.sha256,
        "size_bytes": checkpoint.size_bytes,
        "kind": checkpoint.kind,
        "verified": checkpoint.verified,
        "promoted": checkpoint.promoted,
        "created_at": checkpoint.created_at,
    }
    if include_metadata:
        payload["metadata"] = checkpoint.checkpoint_metadata
    return payload


def register_checkpoint(
    *,
    run_id: str | None,
    path: str | Path,
    kind: str = "periodic",
    verify: bool = True,
) -> Checkpoint:
    checkpoint_path = Path(path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    if verify:
        _manager_for(checkpoint_path).verify_integrity(checkpoint_path)
    metadata = _metadata_summary(checkpoint_path)
    step = int((metadata.get("state") or {}).get("global_step") or 0)
    with SessionLocal() as session:
        existing = session.query(Checkpoint).filter(Checkpoint.path == str(checkpoint_path)).one_or_none()
        if existing is not None:
            existing.verified = bool(verify)
            existing.checkpoint_metadata = metadata
            existing.step = step
            existing.size_bytes = checkpoint_path.stat().st_size
            session.commit()
            session.expunge(existing)
            return existing
        record = Checkpoint(
            id=uuid.uuid4().hex,
            run_id=run_id,
            path=str(checkpoint_path),
            step=step,
            sha256=_sha256(checkpoint_path),
            size_bytes=checkpoint_path.stat().st_size,
            kind=kind,
            verified=bool(verify),
            checkpoint_metadata=metadata,
        )
        session.add(record)
        session.commit()
        session.expunge(record)
    log_event(
        "Checkpoint registered",
        source="checkpoints",
        run_id=run_id,
        details={"path": str(checkpoint_path), "step": step, "verified": bool(verify)},
    )
    return record


def register_run_checkpoints(run_id: str, run_dir: str | Path) -> list[Checkpoint]:
    registered: list[Checkpoint] = []
    for path in sorted(Path(run_dir).glob("checkpoint_step_*.pt")):
        try:
            registered.append(register_checkpoint(run_id=run_id, path=path))
        except Exception as exc:  # noqa: BLE001 - one bad checkpoint must not hide others
            log_event(
                "Checkpoint verification failed",
                source="checkpoints",
                level="error",
                run_id=run_id,
                details={"path": str(path), "error": f"{type(exc).__name__}: {exc}"},
            )
    return registered


def list_checkpoints(run_id: str | None = None) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        query = session.query(Checkpoint).order_by(Checkpoint.created_at.desc())
        if run_id:
            query = query.filter(Checkpoint.run_id == run_id)
        rows = query.all()
        return [_serialize(row, include_metadata=False) for row in rows]


def get_checkpoint(checkpoint_id: str) -> Checkpoint:
    with SessionLocal() as session:
        record = session.get(Checkpoint, checkpoint_id)
        if record is None:
            raise KeyError(f"Unknown checkpoint: {checkpoint_id}")
        session.expunge(record)
        return record


def checkpoint_details(checkpoint_id: str) -> dict[str, Any]:
    checkpoint = get_checkpoint(checkpoint_id)
    path = Path(checkpoint.path)
    details = _serialize(checkpoint)
    details["exists"] = path.is_file()
    if path.is_file():
        try:
            _manager_for(path).verify_integrity(path)
            details["integrity"] = {"ok": True, "sidecar": True}
        except Exception as exc:  # noqa: BLE001 - report, do not raise
            details["integrity"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        details["sidecar_path"] = str(path.with_suffix(path.suffix + ".sha256"))
    evaluations = _evaluations_for(checkpoint_id)
    details["evaluations"] = evaluations
    details["promotion_ready"] = any(
        evaluation["status"] == "completed" and evaluation["owner_approved"]
        for evaluation in evaluations
    )
    return details


def verify_checkpoint(checkpoint_id: str) -> dict[str, Any]:
    checkpoint = get_checkpoint(checkpoint_id)
    path = Path(checkpoint.path)
    _manager_for(path).verify_integrity(path)
    metadata = _metadata_summary(path)
    with SessionLocal() as session:
        record = session.get(Checkpoint, checkpoint_id)
        if record is not None:
            record.verified = True
            record.sha256 = _sha256(path)
            record.size_bytes = path.stat().st_size
            record.checkpoint_metadata = metadata
            session.commit()
    log_event(
        "Checkpoint integrity verified",
        source="checkpoints",
        run_id=checkpoint.run_id,
        details={"checkpoint_id": checkpoint_id, "path": str(path)},
    )
    return checkpoint_details(checkpoint_id)


def _evaluations_for(checkpoint_id: str) -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = (
            session.query(Evaluation)
            .filter(Evaluation.checkpoint_id == checkpoint_id)
            .order_by(Evaluation.created_at.desc())
            .all()
        )
        return [
            {
                "id": row.id,
                "status": row.status,
                "owner_approved": row.owner_approved,
                "created_at": row.created_at,
                "completed_at": row.completed_at,
                "fixture_set": row.fixture_set,
            }
            for row in rows
        ]


def resume_metadata(checkpoint_id: str) -> dict[str, Any]:
    checkpoint = get_checkpoint(checkpoint_id)
    path = Path(checkpoint.path)
    _manager_for(path).verify_integrity(path)
    metadata = _metadata_summary(path)
    training_config = metadata.get("training_config") or {}
    if not training_config:
        raise ValueError("Checkpoint has no stored training configuration")
    with SessionLocal() as session:
        run = session.get(TrainingRun, checkpoint.run_id) if checkpoint.run_id else None
        run_summary = (
            {
                "id": run.id,
                "name": run.name,
                "objective": run.objective,
                "dataset_id": run.dataset_id,
                "tokenizer_artifact": run.tokenizer_artifact,
                "model_config_path": run.model_config_path,
            }
            if run is not None
            else None
        )
    return {
        "checkpoint": _serialize(checkpoint),
        "checkpoint_metadata": metadata,
        "training_config": training_config,
        "dataset_id": run_summary["dataset_id"] if run_summary else None,
        "tokenizer_artifact": (run_summary or {}).get("tokenizer_artifact"),
        "model_config_path": (run_summary or {}).get("model_config_path"),
        "resume_of": run_summary["id"] if run_summary else None,
        "run": run_summary,
        "note": (
            "Resuming requires the exact stored training configuration, dataset version, split, "
            "model configuration, and tokenizer artifact."
        ),
    }


def promote_checkpoint(checkpoint_id: str, *, reference: str, note: str | None = None) -> Checkpoint:
    """Owner-gated promotion: requires a completed, owner-approved evaluation."""

    if not reference.strip():
        raise ValueError("Promoting a checkpoint requires an owner approval reference")
    checkpoint = get_checkpoint(checkpoint_id)
    with SessionLocal() as session:
        evaluations = (
            session.query(Evaluation)
            .filter(
                Evaluation.checkpoint_id == checkpoint_id,
                Evaluation.status == "completed",
                Evaluation.owner_approved.is_(True),
            )
            .order_by(Evaluation.completed_at.desc())
            .all()
        )
        if not evaluations:
            raise ValueError(
                "Checkpoint promotion requires a completed evaluation approved by the owner"
            )
        if checkpoint.promoted:
            session.expunge(checkpoint)
            return checkpoint
        record = session.get(Checkpoint, checkpoint_id)
        assert record is not None
        record.promoted = True
        session.add(
            Approval(
                kind="checkpoint_promotion",
                subject_id=checkpoint_id,
                decision="approved",
                reference=reference.strip(),
                note=note,
                created_at=utcnow(),
            )
        )
        session.commit()
        session.expunge(record)
    log_event(
        "Checkpoint promoted by owner",
        source="checkpoints",
        run_id=checkpoint.run_id,
        details={
            "checkpoint_id": checkpoint_id,
            "reference": reference,
            "evaluation_id": evaluations[0].id,
        },
    )
    return get_checkpoint(checkpoint_id)