"""Repository import, review, exclusion, and inspection endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, or_

from ..config import get_settings
from ..db import SessionLocal
from ..models import EventLog, Job, Repository, RepositoryFile, utcnow
from ..services.ingestion import (
    create_repository,
    submit_import,
    submit_reprocess,
)
from ..services.license_service import classify_owner_decision
from ..services.security import UnsafeSourceError
from .serializers import repository_dict

router = APIRouter(prefix="/api/repositories", tags=["repositories"])

ACTIVE_STATES = {"cloning", "inspecting", "processing"}


class ImportRequest(BaseModel):
    url: str | None = None
    urls: list[str] = Field(default_factory=list)
    pasted: str | None = None


class LicenseReviewRequest(BaseModel):
    decision: str
    note: str | None = None


class ExcludeRequest(BaseModel):
    excluded: bool = True


def _get_repository(repository_id: str) -> Repository:
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Repository not found")
        session.expunge(record)
        return record


@router.post("/import")
def import_repositories(request: ImportRequest) -> dict[str, Any]:
    candidates: list[str] = []
    if request.url:
        candidates.append(request.url)
    candidates.extend(request.urls)
    if request.pasted:
        candidates.extend(
            line.strip()
            for line in request.pasted.replace(",", "\n").splitlines()
            if line.strip()
        )
    unique: list[str] = []
    for candidate in candidates:
        if candidate not in unique:
            unique.append(candidate)
    if not unique:
        raise HTTPException(status_code=400, detail="Provide at least one repository URL")
    if len(unique) > 50:
        raise HTTPException(status_code=400, detail="At most 50 repositories per import request")

    results: list[dict[str, Any]] = []
    for url in unique:
        try:
            repository = create_repository(url)
        except (UnsafeSourceError, ValueError, OSError) as exc:
            results.append({"url": url, "ok": False, "error": str(exc)})
            continue
        results.append(
            {
                "url": url,
                "ok": True,
                "repository": repository_dict(repository),
            }
        )
    if len(unique) == 1 and results and not results[0]["ok"]:
        raise HTTPException(status_code=400, detail=results[0]["error"])
    queued = sum(1 for item in results if item["ok"])
    return {"requested": len(unique), "queued": queued, "results": results}


@router.get("")
def list_repositories(
    status: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    with SessionLocal() as session:
        query = session.query(Repository)
        if status:
            query = query.filter(Repository.status == status)
        if search:
            pattern = f"%{search.strip()}%"
            query = query.filter(
                or_(Repository.name.ilike(pattern), Repository.url.ilike(pattern))
            )
        total = query.with_entities(func.count(Repository.id)).scalar() or 0
        rows = (
            query.order_by(Repository.created_at.desc())
            .offset(offset)
            .limit(limit)
            .all()
        )
        ids = {row.id for row in rows}
        recent_jobs = (
            session.query(Job).order_by(Job.created_at.desc()).limit(500).all()
        )
        latest_job: dict[str, dict[str, Any]] = {}
        for job in recent_jobs:
            repository_id = (job.params or {}).get("repository_id")
            if repository_id in ids and repository_id not in latest_job:
                latest_job[repository_id] = {
                    "id": job.id,
                    "kind": job.kind,
                    "status": job.status,
                    "stage": job.stage,
                    "progress": job.progress,
                    "message": job.message,
                    "error": job.error,
                    "created_at": job.created_at,
                    "started_at": job.started_at,
                    "last_activity_at": job.last_activity_at,
                }
        items = []
        for row in rows:
            payload = repository_dict(row)
            payload["job"] = latest_job.get(row.id)
            items.append(payload)
        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": items,
        }


@router.get("/{repository_id}")
def repository_detail(repository_id: str) -> dict[str, Any]:
    repository = _get_repository(repository_id)
    with SessionLocal() as session:
        decision_counts = dict(
            session.query(RepositoryFile.decision, func.count(RepositoryFile.id))
            .filter(RepositoryFile.repository_id == repository_id)
            .group_by(RepositoryFile.decision)
            .all()
        )
        reason_counts = dict(
            session.query(RepositoryFile.reason, func.count(RepositoryFile.id))
            .filter(
                RepositoryFile.repository_id == repository_id,
                RepositoryFile.decision == "rejected",
            )
            .group_by(RepositoryFile.reason)
            .all()
        )
        jobs = (
            session.query(Job)
            .order_by(Job.created_at.desc())
            .limit(250)
            .all()
        )
        jobs = [
            job for job in jobs if (job.params or {}).get("repository_id") == repository_id
        ][:20]
        payload = repository_dict(repository)
        payload["decisions"] = {key or "unknown": int(value) for key, value in decision_counts.items()}
        payload["rejection_reasons"] = {
            key or "unknown": int(value) for key, value in reason_counts.items()
        }
        payload["jobs"] = [
            {
                "id": job.id,
                "kind": job.kind,
                "status": job.status,
                "stage": job.stage,
                "progress": job.progress,
                "message": job.message,
                "error": job.error,
                "attempt": job.attempt,
                "created_at": job.created_at,
                "started_at": job.started_at,
                "last_activity_at": job.last_activity_at,
                "finished_at": job.finished_at,
            }
            for job in jobs
        ]
    return payload


@router.get("/{repository_id}/files")
def repository_files(
    repository_id: str,
    decision: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    _get_repository(repository_id)
    with SessionLocal() as session:
        query = session.query(RepositoryFile).filter(
            RepositoryFile.repository_id == repository_id
        )
        if decision:
            query = query.filter(RepositoryFile.decision == decision)
        total = query.with_entities(func.count(RepositoryFile.id)).scalar() or 0
        rows = query.order_by(RepositoryFile.path).offset(offset).limit(limit).all()
        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": [
                {
                    "path": row.path,
                    "language": row.language,
                    "content_type": row.content_type,
                    "category": row.category,
                    "decision": row.decision,
                    "reason": row.reason,
                    "size_bytes": row.size_bytes,
                    "line_count": row.line_count,
                    "chunk_count": row.chunk_count,
                    "token_estimate": row.token_estimate,
                    "sha256": row.sha256,
                }
                for row in rows
            ],
        }


@router.get("/{repository_id}/logs")
def repository_logs(
    repository_id: str,
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    _get_repository(repository_id)
    with SessionLocal() as session:
        rows = (
            session.query(EventLog)
            .filter(EventLog.repository_id == repository_id)
            .order_by(EventLog.id.desc())
            .limit(limit)
            .all()
        )
        return {
            "items": [
                {
                    "id": row.id,
                    "created_at": row.created_at,
                    "level": row.level,
                    "source": row.source,
                    "message": row.message,
                    "details": row.details,
                }
                for row in rows
            ]
        }


@router.post("/{repository_id}/license")
def review_license(repository_id: str, request: LicenseReviewRequest) -> dict[str, Any]:
    repository = _get_repository(repository_id)
    if repository.status in ACTIVE_STATES:
        raise HTTPException(status_code=409, detail="Repository import is still running")
    try:
        decision, note = classify_owner_decision(request.decision, request.note)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if decision == "approved":
        new_status = "completed" if repository.samples else "rejected"
    elif decision == "rejected":
        new_status = "rejected"
    else:
        new_status = "licence_review" if repository.samples else "pending"
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        assert record is not None
        record.license_status = decision
        record.license_review_note = note
        record.license_reviewed_at = utcnow()
        record.license_auto = False
        record.status = new_status
        record.updated_at = utcnow()
        session.commit()
    from ..services.events import log_event

    log_event(
        "Licence review recorded",
        source="ingestion",
        level="info" if decision != "rejected" else "warning",
        repository_id=repository_id,
        details={"decision": decision, "note": note},
    )
    return repository_dict(_get_repository(repository_id))


@router.post("/{repository_id}/exclude")
def exclude_repository(repository_id: str, request: ExcludeRequest) -> dict[str, Any]:
    repository = _get_repository(repository_id)
    if request.excluded and repository.status in ACTIVE_STATES:
        raise HTTPException(status_code=409, detail="Cannot exclude a repository while importing")
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        assert record is not None
        record.excluded = request.excluded
        record.updated_at = utcnow()
        session.commit()
    from ..services.events import log_event

    log_event(
        "Repository exclusion changed",
        source="ingestion",
        level="warning" if request.excluded else "info",
        repository_id=repository_id,
        details={"excluded": request.excluded},
    )
    return repository_dict(_get_repository(repository_id))


@router.post("/{repository_id}/retry")
def retry_repository(repository_id: str) -> dict[str, Any]:
    repository = _get_repository(repository_id)
    if repository.status in ACTIVE_STATES:
        raise HTTPException(status_code=409, detail="Repository import is already running")
    from ..services.jobs import get_runner

    active = get_runner().find_active_repository_job(repository_id)
    if active:
        raise HTTPException(status_code=409, detail=f"Repository already has an active job: {active}")
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        assert record is not None
        record.status = "pending"
        record.stage = "queued"
        record.error = None
        record.notes = None
        record.updated_at = utcnow()
        record.last_activity_at = utcnow()
        session.commit()
    job_id = submit_import(repository_id)
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        if record is not None:
            record.import_job_id = job_id
            session.commit()
    return {"repository_id": repository_id, "job_id": job_id, "status": "pending"}


@router.post("/{repository_id}/reprocess")
def reprocess_repository(repository_id: str) -> dict[str, Any]:
    repository = _get_repository(repository_id)
    if repository.status in ACTIVE_STATES:
        raise HTTPException(status_code=409, detail="Repository import is already running")
    from ..services.jobs import get_runner

    active = get_runner().find_active_repository_job(repository_id)
    if active:
        raise HTTPException(status_code=409, detail=f"Repository already has an active job: {active}")
    job_id = submit_reprocess(repository_id)
    with SessionLocal() as session:
        record = session.get(Repository, repository_id)
        if record is not None:
            record.import_job_id = job_id
            record.stage = "queued"
            record.updated_at = utcnow()
            record.last_activity_at = utcnow()
            session.commit()
    return {"repository_id": repository_id, "job_id": job_id, "status": "reprocessing"}