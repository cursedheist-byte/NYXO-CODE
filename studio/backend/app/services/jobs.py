"""Persistent background jobs with staged concurrency, heartbeats, and recovery."""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

from sqlalchemy import func, select

from ..config import get_settings
from ..db import SessionLocal
from ..models import Job, Repository, utcnow
from .events import log_event

logger = logging.getLogger("nyxo.studio.jobs")

STAGE_TIMEOUT_FIELDS = {
    "queued": None,
    "starting": "processing_timeout_seconds",
    "cloning": "clone_timeout_seconds",
    "inspecting": "processing_timeout_seconds",
    "processing": "processing_timeout_seconds",
    "finalizing": "processing_timeout_seconds",
    "training": None,
}

STAGE_GATES = {
    "cloning": "clone",
    "inspecting": "inspection",
    "processing": "processing",
}


class JobCancelled(RuntimeError):
    pass


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


class Gate:
    """Resizable semaphore for one ingestion stage."""

    def __init__(self, name: str, capacity: int) -> None:
        self.name = name
        self.capacity = max(1, capacity)
        self.active = 0
        self._condition = threading.Condition()

    def set_capacity(self, capacity: int) -> None:
        with self._condition:
            self.capacity = max(1, capacity)
            self._condition.notify_all()

    def acquire(self, cancel_event: threading.Event) -> None:
        with self._condition:
            while self.active >= self.capacity:
                if cancel_event.is_set():
                    raise JobCancelled("Job cancellation requested")
                self._condition.wait(timeout=0.25)
            if cancel_event.is_set():
                raise JobCancelled("Job cancellation requested")
            self.active += 1

    def release(self) -> None:
        with self._condition:
            self.active = max(0, self.active - 1)
            self._condition.notify()

    def snapshot(self) -> dict[str, int]:
        with self._condition:
            return {"active": self.active, "capacity": self.capacity}


@dataclass
class JobContext:
    job_id: str
    kind: str
    cancel_event: threading.Event
    runner: "JobRunner"
    repository_id: str | None = None
    stage: str | None = None
    _last_write: float = 0.0
    _last_report: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled("Job cancellation requested")

    @contextmanager
    def stage_gate(self, stage: str, message: str) -> Iterator[None]:
        gate_name = STAGE_GATES.get(stage)
        if gate_name is None:
            self.set_stage(stage, message)
            yield
            return
        gate = self.runner.gate(gate_name)
        self._write(
            progress=None,
            message=f"Waiting for a free {gate_name} worker",
            stage="queued",
            force=True,
            touch_repository=True,
        )
        gate.acquire(self.cancel_event)
        try:
            self.check_cancelled()
            self.set_stage(stage, message)
            yield
        finally:
            gate.release()

    def set_stage(self, stage: str, message: str, percent: float | None = None) -> None:
        self.stage = stage
        self._write(progress=percent, message=message, stage=stage, force=True, touch_repository=True)
        log_event(
            message,
            source="job",
            job_id=self.job_id,
            repository_id=self.repository_id,
            details={"stage": stage},
        )

    def progress(self, percent: float, message: str | None = None, *, force: bool = False) -> None:
        self.check_cancelled()
        self._write(progress=percent, message=message, stage=self.stage, force=force)

    def heartbeat(self, message: str | None = None) -> None:
        self._write(progress=None, message=message, stage=self.stage, force=True, touch_repository=True)

    def report(
        self,
        *,
        discovered: int | None = None,
        accepted: int | None = None,
        rejected: int | None = None,
        samples: int | None = None,
        tokens: int | None = None,
        notes: str | None = None,
    ) -> None:
        """Persist live counters so the dashboard never shows a frozen 0/0."""

        now = time.monotonic()
        with self._lock:
            if now - self._last_report < 1.0:
                return
            self._last_report = now
        if self.repository_id is None:
            return
        with SessionLocal() as session:
            repository = session.get(Repository, self.repository_id)
            if repository is None:
                return
            if discovered is not None:
                repository.files_total = max(0, int(discovered))
            if accepted is not None:
                repository.files_accepted = max(0, accepted)
            if rejected is not None:
                repository.files_rejected = max(0, rejected)
            if samples is not None:
                repository.samples = max(0, samples)
            if tokens is not None:
                repository.token_estimate = max(0, tokens)
            if notes is not None:
                repository.notes = notes[:4000]
            repository.last_activity_at = utcnow()
            repository.updated_at = utcnow()
            session.commit()

    def _write(
        self,
        *,
        progress: float | None,
        message: str | None,
        stage: str | None,
        force: bool,
        touch_repository: bool = False,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and now - self._last_write < 0.75:
                return
            self._last_write = now
        timestamp = utcnow()
        with SessionLocal() as session:
            job = session.get(Job, self.job_id)
            if job is not None and job.status == "running":
                if progress is not None:
                    job.progress = max(job.progress or 0.0, min(100.0, float(progress)))
                if message is not None:
                    job.message = message[:2000]
                if stage is not None:
                    job.stage = stage
                job.last_activity_at = timestamp
            if touch_repository and self.repository_id is not None:
                repository = session.get(Repository, self.repository_id)
                if repository is not None:
                    repository.last_activity_at = timestamp
                    if stage is not None:
                        repository.stage = stage
            session.commit()


class JobRunner:
    def __init__(self) -> None:
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._functions: dict[str, Callable[[JobContext], dict[str, Any] | None]] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._workers: dict[str, threading.Thread] = {}
        self._stop = threading.Event()
        self._dispatcher: threading.Thread | None = None
        self._watchdog: threading.Thread | None = None
        self._started = False
        self._last_reconfigure = 0.0
        self._gates = {
            "clone": Gate("clone", get_settings().limits.max_concurrent_clones),
            "inspection": Gate("inspection", get_settings().limits.max_concurrent_inspections),
            "processing": Gate("processing", get_settings().limits.max_concurrent_processing),
        }

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._stop.clear()
        self._dispatcher = threading.Thread(
            target=self._dispatch_loop, name="studio-dispatcher", daemon=True
        )
        self._watchdog = threading.Thread(
            target=self._watchdog_loop, name="studio-watchdog", daemon=True
        )
        self._dispatcher.start()
        self._watchdog.start()

    def reconfigure(self) -> None:
        limits = get_settings().limits
        self._gates["clone"].set_capacity(limits.max_concurrent_clones)
        self._gates["inspection"].set_capacity(limits.max_concurrent_inspections)
        self._gates["processing"].set_capacity(limits.max_concurrent_processing)

    def gate(self, name: str) -> Gate:
        return self._gates[name]

    # -- submission --------------------------------------------------------
    def submit(
        self,
        kind: str,
        params: dict[str, Any],
        function: Callable[[JobContext], dict[str, Any] | None],
        *,
        attempt: int = 0,
        reuse_active: bool = True,
    ) -> str:
        self.start()
        repository_id = params.get("repository_id")
        if reuse_active and repository_id:
            active = self.find_active_repository_job(repository_id)
            if active is not None:
                return active
        job_id = uuid.uuid4().hex
        cancel_event = threading.Event()
        with SessionLocal() as session:
            session.add(
                Job(
                    id=job_id,
                    kind=kind,
                    status="queued",
                    params=params,
                    message="Queued",
                    stage="queued",
                    attempt=attempt,
                    created_at=utcnow(),
                    last_activity_at=utcnow(),
                )
            )
            session.commit()
        with self._lock:
            self._cancels[job_id] = cancel_event
            self._functions[job_id] = function
        self._queue.put(job_id)
        log_event(
            f"Queued {kind} job",
            source="job",
            job_id=job_id,
            repository_id=repository_id,
            details={"params": params},
        )
        return job_id

    def find_active_repository_job(self, repository_id: str) -> str | None:
        with SessionLocal() as session:
            rows = session.scalars(
                select(Job)
                .where(Job.status.in_(("queued", "running")))
                .order_by(Job.created_at)
            ).all()
        for job in rows:
            if (job.params or {}).get("repository_id") == repository_id:
                return job.id
        return None

    # -- execution ---------------------------------------------------------
    def _dispatch_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.reconfigure()
                max_jobs = get_settings().limits.max_concurrent_jobs
                with self._lock:
                    active = len(self._workers)
                if active >= max_jobs:
                    time.sleep(0.25)
                    continue
                try:
                    job_id = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                with self._lock:
                    function = self._functions.pop(job_id, None)
                    cancel_event = self._cancels.get(job_id)
                    if function is None or cancel_event is None:
                        continue
                    if job_id in self._workers:
                        continue
                    thread = threading.Thread(
                        target=self._run,
                        args=(job_id, function, cancel_event),
                        name=f"studio-job-{job_id[:8]}",
                        daemon=True,
                    )
                    self._workers[job_id] = thread
                thread.start()
            except Exception:  # noqa: BLE001 - dispatcher must survive
                logger.exception("Dispatcher loop error")
                time.sleep(1.0)

    def _run(
        self,
        job_id: str,
        function: Callable[[JobContext], dict[str, Any] | None],
        cancel_event: threading.Event,
    ) -> None:
        with SessionLocal() as session:
            job = session.get(Job, job_id)
            if job is None:
                self._worker_done(job_id)
                return
            if cancel_event.is_set():
                job.status = "cancelled"
                job.message = "Cancelled before start"
                job.finished_at = utcnow()
                session.commit()
                self._worker_done(job_id)
                return
            job.status = "running"
            job.stage = "starting"
            job.started_at = utcnow()
            job.last_activity_at = utcnow()
            job.message = "Starting"
            job.attempt = (job.attempt or 0) + 1
            session.commit()
            kind = job.kind
            params = job.params or {}
        context = JobContext(
            job_id=job_id,
            kind=kind,
            cancel_event=cancel_event,
            runner=self,
            repository_id=params.get("repository_id"),
        )
        try:
            result = function(context) or {}
            context.check_cancelled()
            with SessionLocal() as session:
                job = session.get(Job, job_id)
                if job is not None and job.status == "running":
                    job.status = "completed"
                    job.progress = 100.0
                    job.result = result
                    job.message = "Completed"
                    job.stage = "completed"
                    job.finished_at = utcnow()
                    job.last_activity_at = utcnow()
                    session.commit()
            log_event(
                f"Completed {kind} job",
                source="job",
                job_id=job_id,
                repository_id=context.repository_id,
                details=result,
            )
        except JobCancelled:
            with SessionLocal() as session:
                job = session.get(Job, job_id)
                if job is not None and job.status in {"running", "queued"}:
                    job.status = "cancelled"
                    job.message = "Cancelled by owner"
                    job.stage = "cancelled"
                    job.finished_at = utcnow()
                    session.commit()
            log_event(
                f"Cancelled {kind} job",
                source="job",
                job_id=job_id,
                repository_id=context.repository_id,
                level="warning",
            )
        except Exception as exc:  # noqa: BLE001 - background boundary
            message = f"{type(exc).__name__}: {exc}"
            with SessionLocal() as session:
                job = session.get(Job, job_id)
                if job is not None and job.status == "running":
                    job.status = "failed"
                    job.error = message[:4000]
                    job.message = "Failed"
                    job.stage = job.stage or "failed"
                    job.finished_at = utcnow()
                    session.commit()
            log_event(
                f"Failed {kind} job",
                source="job",
                job_id=job_id,
                repository_id=context.repository_id,
                level="error",
                details={"error": message, "traceback": traceback.format_exc()[-4000:]},
            )
        finally:
            self._worker_done(job_id)

    def _worker_done(self, job_id: str) -> None:
        with self._lock:
            self._workers.pop(job_id, None)
            self._cancels.pop(job_id, None)

    # -- cancellation ------------------------------------------------------
    def cancel(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancels.get(job_id)
        if event is not None:
            event.set()
        with SessionLocal() as session:
            job = session.get(Job, job_id)
            if job is None:
                return False
            if job.status == "queued":
                job.status = "cancelled"
                job.message = "Cancelled before start"
                job.stage = "cancelled"
                job.finished_at = utcnow()
                session.commit()
                log_event("Cancelled queued job", source="job", job_id=job_id, level="warning")
                return True
            if job.status == "running":
                if event is None:
                    job.status = "interrupted"
                    job.message = "Orphaned job from a previous server process"
                    job.finished_at = utcnow()
                    session.commit()
                    log_event(
                        "Marked orphaned job interrupted",
                        source="job",
                        job_id=job_id,
                        level="warning",
                    )
                    return True
                job.cancel_requested = True
                job.message = "Cancellation requested"
                session.commit()
                log_event("Cancellation requested", source="job", job_id=job_id, level="warning")
                return True
        return False

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            event = self._cancels.get(job_id)
        return bool(event and event.is_set())

    # -- restart and stale handling ---------------------------------------
    def mark_stale_jobs(self) -> int:
        """Mark jobs owned by a previous process as interrupted, never as running forever."""

        count = 0
        with SessionLocal() as session:
            jobs = session.scalars(
                select(Job).where(Job.status.in_(("queued", "running")))
            ).all()
            for job in jobs:
                previous_stage = job.stage or job.status
                job.status = "interrupted"
                job.stage = previous_stage
                job.message = "Server restarted before the job finished"
                job.error = (
                    f"Interrupted while {previous_stage} at {job.last_activity_at or job.started_at or job.created_at}"
                )[:4000]
                job.finished_at = utcnow()
                count += 1
            if count:
                session.commit()
        if count:
            log_event(
                "Marked unfinished jobs as interrupted",
                source="job",
                level="warning",
                details={"count": count},
            )
        return count

    def _watchdog_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._enforce_timeouts()
            except Exception:  # noqa: BLE001 - watchdog must survive
                logger.exception("Watchdog error")
            self._stop.wait(5.0)

    def _stage_timeout(self, stage: str | None) -> int | None:
        field = STAGE_TIMEOUT_FIELDS.get(stage or "", "processing_timeout_seconds")
        if field is None:
            return None
        return int(getattr(get_settings().limits, field))

    def _enforce_timeouts(self, now: datetime | None = None) -> list[str]:
        now = now or datetime.now(timezone.utc)
        expired: list[str] = []
        with SessionLocal() as session:
            jobs = session.scalars(select(Job).where(Job.status == "running")).all()
            for job in jobs:
                limit = self._stage_timeout(job.stage)
                if limit is None:
                    continue
                last = _parse_time(job.last_activity_at or job.started_at)
                if last is None:
                    continue
                stalled = (now - last).total_seconds()
                if stalled <= limit:
                    continue
                reason = (
                    f"Stalled in stage '{job.stage or 'unknown'}' for {int(stalled)}s "
                    f"(configured limit {limit}s). The worker was asked to stop; retry safely."
                )
                job.status = "failed"
                job.error = reason
                job.message = "Stalled"
                job.finished_at = utcnow()
                repository_id = (job.params or {}).get("repository_id")
                if repository_id:
                    repository = session.get(Repository, repository_id)
                    if repository is not None:
                        repository.status = "failed"
                        repository.stage = job.stage
                        repository.error = reason
                        repository.last_activity_at = utcnow()
                        repository.updated_at = utcnow()
                expired.append(job.id)
                session.commit()
                with self._lock:
                    event = self._cancels.get(job.id)
                if event is not None:
                    event.set()
                log_event(
                    "Job stalled and was marked failed",
                    source="job",
                    level="error",
                    job_id=job.id,
                    repository_id=repository_id,
                    details={"stage": job.stage, "stalled_seconds": int(stalled), "limit_seconds": limit},
                )
        return expired

    # -- observability -----------------------------------------------------
    def stats(self) -> dict[str, Any]:
        with SessionLocal() as session:
            rows = session.query(Job.status, func.count(Job.id)).group_by(Job.status).all()
            by_status = {status: int(count) for status, count in rows}
            running = session.scalars(select(Job).where(Job.status == "running")).all()
            queued = session.scalars(
                select(Job).where(Job.status == "queued").order_by(Job.created_at)
            ).all()
        limits = get_settings().limits
        with self._lock:
            active_worker_ids = list(self._workers.keys())
        return {
            "limits": {
                "import_workers": limits.max_concurrent_jobs,
                "clone_workers": limits.max_concurrent_clones,
                "inspection_workers": limits.max_concurrent_inspections,
                "processing_workers": limits.max_concurrent_processing,
                "clone_timeout_seconds": limits.clone_timeout_seconds,
                "processing_timeout_seconds": limits.processing_timeout_seconds,
            },
            "by_status": by_status,
            "queue_length": len(queued),
            "active_workers": len(active_worker_ids),
            "gates": {name: gate.snapshot() for name, gate in self._gates.items()},
            "running": [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "stage": job.stage,
                    "progress": job.progress,
                    "message": job.message,
                    "repository_id": (job.params or {}).get("repository_id"),
                    "started_at": job.started_at,
                    "last_activity_at": job.last_activity_at,
                }
                for job in running
            ],
            "queued": [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "repository_id": (job.params or {}).get("repository_id"),
                    "created_at": job.created_at,
                }
                for job in queued
            ],
        }

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            for event in self._cancels.values():
                event.set()
            workers = list(self._workers.values())
        deadline = time.monotonic() + 5.0
        for thread in workers:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with SessionLocal() as session:
            jobs = session.scalars(select(Job).where(Job.status == "running")).all()
            for job in jobs:
                job.status = "interrupted"
                job.message = "Server shut down before the job finished"
                job.finished_at = utcnow()
            if jobs:
                session.commit()
        with self._lock:
            self._workers.clear()
            self._cancels.clear()
            self._functions.clear()
        self._started = False


_runner: JobRunner | None = None


def get_runner() -> JobRunner:
    global _runner
    if _runner is None:
        _runner = JobRunner()
        _runner.start()
    return _runner


def shutdown_runner() -> None:
    global _runner
    if _runner is not None:
        _runner.shutdown()
        _runner = None
