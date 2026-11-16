"""Event logs and background job inspection."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import func

from ..db import SessionLocal
from ..models import EventLog, Job
from ..services.jobs import get_runner

router = APIRouter(prefix="/api", tags=["logs"])


@router.get("/logs")
def logs(
    level: str | None = Query(default=None),
    source: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    with SessionLocal() as session:
        query = session.query(EventLog)
        if level:
            query = query.filter(EventLog.level == level)
        if source:
            query = query.filter(EventLog.source == source)
        if search:
            query = query.filter(EventLog.message.ilike(f"%{search.strip()}%"))
        total = query.with_entities(func.count(EventLog.id)).scalar() or 0
        rows = query.order_by(EventLog.id.desc()).offset(offset).limit(limit).all()
        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "items": [
                {
                    "id": row.id,
                    "created_at": row.created_at,
                    "level": row.level,
                    "source": row.source,
                    "message": row.message,
                    "details": row.details,
                    "repository_id": row.repository_id,
                    "job_id": row.job_id,
                    "run_id": row.run_id,
                }
                for row in rows
            ],
        }


@router.get("/jobs")
def jobs(
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict[str, Any]:
    with SessionLocal() as session:
        query = session.query(Job)
        if status:
            query = query.filter(Job.status == status)
        rows = query.order_by(Job.created_at.desc()).limit(limit).all()
        return {
            "items": [
                {
                    "id": row.id,
                    "kind": row.kind,
                    "status": row.status,
                    "stage": row.stage,
                    "progress": row.progress,
                    "message": row.message,
                    "params": row.params,
                    "result": row.result,
                    "error": row.error,
                    "attempt": row.attempt,
                    "cancel_requested": row.cancel_requested,
                    "created_at": row.created_at,
                    "started_at": row.started_at,
                    "last_activity_at": row.last_activity_at,
                    "finished_at": row.finished_at,
                }
                for row in rows
            ]
        }


@router.get("/jobs/stats")
def job_stats() -> dict[str, Any]:
    return get_runner().stats()


@router.get("/jobs/{job_id}")
def job_detail(job_id: str) -> dict[str, Any]:
    with SessionLocal() as session:
        row = session.get(Job, job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "id": row.id,
            "kind": row.kind,
            "status": row.status,
            "stage": row.stage,
            "progress": row.progress,
            "message": row.message,
            "params": row.params,
            "result": row.result,
            "error": row.error,
            "attempt": row.attempt,
            "cancel_requested": row.cancel_requested,
            "created_at": row.created_at,
            "started_at": row.started_at,
            "last_activity_at": row.last_activity_at,
            "finished_at": row.finished_at,
        }


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    cancelled = get_runner().cancel(job_id)
    if not cancelled:
        raise HTTPException(status_code=409, detail="Job is not running or is unknown")
    return {"job_id": job_id, "cancel_requested": True}