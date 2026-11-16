"""Overview dashboard data, derived entirely from persisted studio state."""

from __future__ import annotations

from collections import Counter

from fastapi import APIRouter
from sqlalchemy import func

from ..config import get_settings
from ..db import SessionLocal
from ..models import Checkpoint, Dataset, EventLog, Job, Repository, TrainingRun
from ..services.monitor import hardware_snapshot
from .serializers import dataset_dict, repository_dict, training_run_dict

router = APIRouter(prefix="/api/overview", tags=["overview"])

REPOSITORY_STATES = (
    "pending",
    "cloning",
    "inspecting",
    "licence_review",
    "processing",
    "completed",
    "rejected",
    "failed",
)
DATASET_STATES = ("queued", "building", "ready", "frozen", "failed")
RUN_STATES = ("queued", "running", "stopping", "completed", "stopped", "failed", "interrupted")


@router.get("")
def overview() -> dict:
    settings = get_settings()
    with SessionLocal() as session:
        repository_counts = Counter(
            status or "unknown"
            for (status,) in session.query(Repository.status).all()
        )
        dataset_counts = Counter(
            status or "unknown" for (status,) in session.query(Dataset.status).all()
        )
        run_counts = Counter(
            status or "unknown" for (status,) in session.query(TrainingRun.status).all()
        )
        approved_repositories = (
            session.query(func.count(Repository.id))
            .filter(Repository.status == "completed", Repository.license_status == "approved")
            .scalar()
            or 0
        )
        review_repositories = (
            session.query(func.count(Repository.id))
            .filter(Repository.status == "licence_review")
            .scalar()
            or 0
        )
        frozen_datasets = (
            session.query(func.count(Dataset.id)).filter(Dataset.status == "frozen").scalar() or 0
        )
        promoted_checkpoints = (
            session.query(func.count(Checkpoint.id)).filter(Checkpoint.promoted.is_(True)).scalar()
            or 0
        )
        active_jobs = (
            session.query(Job)
            .filter(Job.status.in_(("queued", "running")))
            .order_by(Job.created_at.desc())
            .all()
        )
        total_records = session.query(func.coalesce(func.sum(Dataset.records), 0)).scalar() or 0
        total_tokens = session.query(func.coalesce(func.sum(Dataset.tokens), 0)).scalar() or 0
        recent_repositories = (
            session.query(Repository).order_by(Repository.created_at.desc()).limit(6).all()
        )
        recent_datasets = (
            session.query(Dataset).order_by(Dataset.created_at.desc()).limit(6).all()
        )
        recent_runs = (
            session.query(TrainingRun).order_by(TrainingRun.started_at.desc().nullslast()).limit(6).all()
        )
        events = session.query(EventLog).order_by(EventLog.id.desc()).limit(40).all()
        event_payload = [
            {
                "id": event.id,
                "created_at": event.created_at,
                "level": event.level,
                "source": event.source,
                "message": event.message,
                "details": event.details,
                "repository_id": event.repository_id,
                "job_id": event.job_id,
                "run_id": event.run_id,
            }
            for event in events
        ]

    return {
        "studio": {
            "name": "NYXO REPOSITORY TRAINING STUDIO",
            "nyxo_root": str(settings.nyxo_root),
            "workspace_dir": str(settings.workspace_dir),
            "bind": f"{settings.bind_host}:{settings.bind_port}",
            "local_imports_enabled": settings.allow_local_imports,
        },
        "repositories": {
            "total": sum(repository_counts.values()),
            "by_status": {name: repository_counts.get(name, 0) for name in REPOSITORY_STATES},
            "approved": int(approved_repositories),
            "awaiting_licence_review": int(review_repositories),
        },
        "datasets": {
            "total": sum(dataset_counts.values()),
            "by_status": {name: dataset_counts.get(name, 0) for name in DATASET_STATES},
            "frozen": int(frozen_datasets),
            "records": int(total_records),
            "tokens": int(total_tokens),
        },
        "training": {
            "total": sum(run_counts.values()),
            "by_status": {name: run_counts.get(name, 0) for name in RUN_STATES},
            "active": len(active_jobs),
            "promoted_checkpoints": int(promoted_checkpoints),
        },
        "jobs": [
            {
                "id": job.id,
                "kind": job.kind,
                "status": job.status,
                "progress": job.progress,
                "message": job.message,
                "created_at": job.created_at,
                "started_at": job.started_at,
            }
            for job in active_jobs
        ],
        "recent": {
            "repositories": [repository_dict(item) for item in recent_repositories],
            "datasets": [dataset_dict(item) for item in recent_datasets],
            "runs": [training_run_dict(item) for item in recent_runs],
            "events": event_payload,
        },
        "hardware": hardware_snapshot(),
    }