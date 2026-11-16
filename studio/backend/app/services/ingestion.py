"""Repository import and reprocessing jobs."""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path

from sqlalchemy import delete, select

from ..config import get_settings
from ..db import SessionLocal
from ..models import Job, Repository, RepositoryFile, utcnow
from .events import log_event
from .git_service import (
    CloneState,
    GitCommandError,
    clone_repository,
    list_tracked_files,
    repository_metadata,
    verify_clone,
)
from .jobs import JobCancelled, JobContext, get_runner
from .license_service import detect_license
from .repo_intelligence import extract_repository_content
from .security import UnsafeSourceError, repository_directory, validate_repository_url

RECOVERABLE_REPOSITORY_STATES = ("pending", "cloning", "inspecting", "processing")
TERMINAL_REPOSITORY_STATES = ("completed", "licence_review", "rejected", "failed")


def create_repository(url: str) -> Repository:
    settings = get_settings()
    source = validate_repository_url(url, settings)
    with SessionLocal() as session:
        existing = (
            session.query(Repository).filter(Repository.url == source.url).one_or_none()
        )
        if existing is not None:
            raise ValueError(f"Repository has already been added: {existing.name}")
        repository = Repository(
            id=uuid.uuid4().hex,
            url=source.url,
            name=source.name,
            source_kind=source.kind,
            status="pending",
            stage="queued",
            languages={},
            license_status="pending",
            last_activity_at=utcnow(),
        )
        session.add(repository)
        session.commit()
        repository_id = repository.id
    log_event(
        "Repository queued for import",
        source="ingestion",
        repository_id=repository_id,
        details={"url": source.url, "source_kind": source.kind},
    )
    job_id = submit_import(repository_id)
    with SessionLocal() as session:
        repository = session.get(Repository, repository_id)
        if repository is not None:
            repository.import_job_id = job_id
            session.commit()
        return repository  # type: ignore[return-value]


def submit_import(repository_id: str, *, attempt: int = 0) -> str:
    return get_runner().submit(
        "import_repository",
        {"repository_id": repository_id},
        lambda context: run_import(context, repository_id),
        attempt=attempt,
    )


def submit_reprocess(repository_id: str, *, attempt: int = 0) -> str:
    return get_runner().submit(
        "reprocess_repository",
        {"repository_id": repository_id},
        lambda context: run_reprocess(context, repository_id),
        attempt=attempt,
    )


def _update(repository_id: str, **fields) -> None:
    fields["updated_at"] = utcnow()
    fields.setdefault("last_activity_at", utcnow())
    with SessionLocal() as session:
        repository = session.get(Repository, repository_id)
        if repository is None:
            return
        for key, value in fields.items():
            setattr(repository, key, value)
        session.commit()


def _fail(repository_id: str, stage: str, message: str) -> None:
    _update(repository_id, status="failed", stage=stage, error=message[:4000])
    log_event(
        "Repository import failed",
        source="ingestion",
        level="error",
        repository_id=repository_id,
        details={"stage": stage, "error": message[:2000]},
    )


def _directory_bytes(path: Path) -> int:
    total = 0
    for root, _directories, files in os.walk(path):
        for filename in files:
            try:
                total += (Path(root) / filename).stat().st_size
            except OSError:
                continue
    return total


def _workspace_repository_bytes(settings, *, exclude: str | None = None) -> int:
    root = settings.workspace_dir / "repos"
    if not root.is_dir():
        return 0
    total = 0
    for child in root.iterdir():
        if exclude and child.name == exclude:
            continue
        if child.is_dir():
            total += _directory_bytes(child)
    return total


def _clear_clone(clone_path: Path) -> None:
    if not clone_path.exists():
        return
    shutil.rmtree(clone_path, ignore_errors=True)
    if not clone_path.exists():
        return
    for child in clone_path.rglob("*"):
        try:
            os.chmod(child, 0o700)
        except OSError:
            continue
    shutil.rmtree(clone_path, ignore_errors=True)


def _clone_with_retries(
    context: JobContext,
    source,
    clone_path: Path,
) -> tuple[Path, object, dict]:
    """Clone once, reusing a verified clone, retrying only transient network failures."""

    settings = get_settings()
    state = verify_clone(clone_path) if clone_path.exists() else None
    if state is not None and state.valid:
        metadata = repository_metadata(clone_path)
        log_event(
            "Reusing verified clone",
            source="ingestion",
            repository_id=context.repository_id,
            details={"commit": metadata.commit_hash, "tracked_files": state.tracked_files},
        )
        return clone_path, metadata, {
            "clone_reused": True,
            "clone_duration_ms": 0,
            "git_exit_code": 0,
            "tracked_files": state.tracked_files,
        }
    if state is not None and state.empty:
        return clone_path, None, {"empty_repository": True}
    if clone_path.exists():
        log_event(
            "Removing incomplete clone before retry",
            source="ingestion",
            level="warning",
            repository_id=context.repository_id,
            details={"reason": state.reason if state else "unknown"},
        )
        _clear_clone(clone_path)

    attempts_allowed = settings.limits.retry_limit + 1
    last_error: GitCommandError | None = None
    clone_info: dict = {}
    for attempt in range(1, attempts_allowed + 1):
        context.check_cancelled()
        if attempt > 1:
            delay = min(2.0 * (attempt - 1), 10.0)
            context.heartbeat(f"Retrying clone after transient Git failure (attempt {attempt}/{attempts_allowed})")
            time.sleep(delay)
        _clear_clone(clone_path)
        log_event(
            "Cloning repository",
            source="ingestion",
            repository_id=context.repository_id,
            details={
                "attempt": attempt,
                "max_attempts": attempts_allowed,
                "timeout_seconds": settings.limits.clone_timeout_seconds,
            },
        )
        try:
            report = clone_repository(
                source,
                clone_path,
                timeout=settings.limits.clone_timeout_seconds,
                cancel_check=context.check_cancelled,
                heartbeat=lambda: context.heartbeat("Cloning repository"),
            )
            clone_info = {
                "attempt": attempt,
                "clone_duration_ms": report.duration_ms,
                "git_exit_code": report.exit_code,
                "clone_reused": False,
            }
            state = verify_clone(clone_path)
            if state.empty:
                return clone_path, None, {"empty_repository": True, **clone_info}
            if not state.valid:
                raise GitCommandError(
                    f"Clone verification failed: {state.reason}",
                    stderr=state.reason or "",
                    command="git clone",
                )
            metadata = repository_metadata(clone_path)
            log_event(
                "Clone verified",
                source="ingestion",
                repository_id=context.repository_id,
                details={
                    **clone_info,
                    "commit": metadata.commit_hash,
                    "tracked_files": state.tracked_files,
                },
            )
            return clone_path, metadata, {**clone_info, "tracked_files": state.tracked_files}
        except GitCommandError as exc:
            last_error = exc
            _clear_clone(clone_path)
            log_event(
                "Clone attempt failed",
                source="ingestion",
                level="warning",
                repository_id=context.repository_id,
                details={
                    "attempt": attempt,
                    "exit_code": exc.exit_code,
                    "timed_out": exc.timed_out,
                    "transient": exc.transient,
                    "error": str(exc)[:1000],
                },
            )
            if not exc.transient:
                raise
            if attempt >= attempts_allowed:
                raise GitCommandError(
                    f"Clone failed after {attempts_allowed} attempts: {exc}",
                    exit_code=exc.exit_code,
                    stderr=exc.stderr,
                    timed_out=exc.timed_out,
                    command=exc.command,
                ) from exc
    if last_error is not None:
        raise last_error
    raise GitCommandError("Repository clone did not produce a usable directory")


def _prepare_directory(repository_id: str) -> tuple[Path, Path]:
    settings = get_settings()
    root = repository_directory(settings, repository_id)
    root.mkdir(parents=True, exist_ok=True)
    return root, root / "repo"


def _persist_outcomes(repository_id: str, outcomes) -> None:
    rows = []
    for outcome in outcomes:
        rows.append(
            {
                "repository_id": repository_id,
                "path": outcome.path,
                "language": outcome.language,
                "content_type": outcome.content_type,
                "category": outcome.category,
                "decision": outcome.decision,
                "reason": outcome.reason,
                "size_bytes": outcome.size_bytes,
                "sha256": outcome.sha256,
                "line_count": outcome.line_count,
                "chunk_count": outcome.chunk_count,
                "token_estimate": outcome.token_estimate,
                "file_metadata": {
                    "chunk_total": outcome.chunk_count,
                    "decided_at": utcnow(),
                },
            }
        )
    with SessionLocal() as session:
        session.execute(delete(RepositoryFile).where(RepositoryFile.repository_id == repository_id))
        for start in range(0, len(rows), 5000):
            session.bulk_insert_mappings(RepositoryFile, rows[start : start + 5000])
        session.commit()


def _progress_handler(context: JobContext, *, max_samples: int):
    def handler(payload: dict) -> None:
        stage = payload.get("stage", "scanning")
        done = int(payload.get("files_done", 0))
        total = max(int(payload.get("files_total", 0)), 1)
        accepted = int(payload.get("files_accepted", 0))
        rejected = int(payload.get("files_rejected", 0))
        samples = int(payload.get("samples", 0))
        tokens = int(payload.get("tokens", 0))
        if stage == "scanning":
            percent = 40.0 + 30.0 * min(done, total) / total
        elif stage == "deduplicating":
            percent = 72.0
        else:
            percent = 75.0 + 20.0 * min(samples, max_samples) / max(max_samples, 1)
        context.progress(
            percent,
            f"{stage.replace('_', ' ').title()}: {done}/{total} files, "
            f"{accepted} accepted, {rejected} rejected, {samples} samples",
        )
        context.report(
            discovered=total,
            accepted=accepted,
            rejected=rejected,
            samples=samples,
            tokens=tokens,
        )

    return handler


def _process_clone(
    context: JobContext,
    repository_id: str,
    clone_path: Path,
    *,
    metadata,
    clone_info: dict | None = None,
) -> dict:
    settings = get_settings()
    with SessionLocal() as session:
        repository = session.get(Repository, repository_id)
        if repository is None:
            raise ValueError("Repository record disappeared")
        url = repository.url
        name = repository.name
        previous_license = {
            "status": repository.license_status,
            "sha256": repository.license_sha256,
            "note": repository.license_review_note,
            "reviewed_at": repository.license_reviewed_at,
            "auto": repository.license_auto,
        }

    with context.stage_gate("inspecting", "Detecting licence and repository metadata"):
        context.progress(30.0, "Detecting licence")
        license_detection = detect_license(clone_path, settings, repository_id)
    license_status = license_detection.status
    license_note = license_detection.note
    license_auto = license_detection.auto
    license_reviewed_at = utcnow() if license_detection.auto else None
    if (
        previous_license["status"] == "approved"
        and not previous_license["auto"]
        and previous_license["sha256"] == license_detection.sha256
    ):
        license_status = "approved"
        license_note = previous_license["note"]
        license_auto = False
        license_reviewed_at = previous_license["reviewed_at"]
    _update(
        repository_id,
        status="inspecting",
        stage="licensing",
        license_name=license_detection.name,
        license_spdx=license_detection.spdx,
        license_status=license_status,
        license_path=license_detection.source_path,
        license_sha256=license_detection.sha256,
        license_source=license_detection.source,
        license_review_note=license_note,
        license_auto=license_auto,
        license_reviewed_at=license_reviewed_at,
        default_branch=metadata.default_branch,
        commit_hash=metadata.commit_hash,
        commit_date=metadata.commit_date,
        size_bytes=metadata.worktree_bytes,
    )
    log_event(
        "Licence detection finished",
        source="ingestion",
        repository_id=repository_id,
        details={
            "spdx": license_detection.spdx,
            "status": license_status,
            "source": license_detection.source,
            "auto_approved": license_auto,
        },
    )

    with context.stage_gate("processing", "Filtering and classifying repository files"):
        tracked_files = list_tracked_files(clone_path, cancel_check=context.check_cancelled)
        _update(
            repository_id,
            status="processing",
            stage="scanning",
            files_total=len(tracked_files),
            files_accepted=0,
            files_rejected=0,
            samples=0,
            error=None,
        )
        if not tracked_files:
            _update(
                repository_id,
                status="rejected",
                stage=None,
                error="Repository contains no tracked files",
                processed_at=utcnow(),
                notes="Tracked-file discovery returned zero files (empty or submodule-only repository).",
            )
            context.progress(100.0, "Repository rejected: no tracked files")
            return {
                "repository_id": repository_id,
                "name": name,
                "status": "rejected",
                "reason": "no_tracked_files",
            }

        used_other = _workspace_repository_bytes(settings, exclude=repository_id)
        storage_cap = settings.limits.max_processing_storage_mb * 1024 * 1024
        if used_other + metadata.worktree_bytes > storage_cap:
            reason = (
                f"Processing storage would exceed the configured limit: "
                f"{used_other + metadata.worktree_bytes} bytes used/needed vs "
                f"{storage_cap} bytes (max_processing_storage_mb={settings.limits.max_processing_storage_mb})."
            )
            _clear_clone(clone_path)
            _update(repository_id, status="rejected", stage=None, error=reason, notes=reason, processed_at=utcnow())
            log_event(
                "Repository rejected for exceeding processing storage",
                source="ingestion",
                repository_id=repository_id,
                level="warning",
                details={"used_bytes": used_other, "clone_bytes": metadata.worktree_bytes, "cap_bytes": storage_cap},
            )
            context.progress(100.0, "Repository rejected by storage policy")
            return {"repository_id": repository_id, "status": "rejected", "reason": "storage_limit"}
        sample_budget = max(0, storage_cap - used_other - metadata.worktree_bytes)

        sample_path = repository_directory(settings, repository_id) / "samples.jsonl"
        context.progress(40.0, f"Scanning {len(tracked_files)} tracked files")
        summary, outcomes = extract_repository_content(
            repository_path=clone_path,
            repository_id=repository_id,
            repository_url=url,
            commit_hash=metadata.commit_hash,
            license_spdx=license_detection.spdx,
            license_name=license_detection.name,
            settings=settings,
            tracked_files=tracked_files,
            sample_path=sample_path,
            cancel_check=context.check_cancelled,
            progress=_progress_handler(context, max_samples=settings.limits.max_total_samples),
            max_storage_bytes=sample_budget,
        )
        context.check_cancelled()
        context.set_stage("finalizing", "Saving file-level decisions and provenance", 96.0)
        _persist_outcomes(repository_id, outcomes)

    final_status = "completed"
    if summary.samples == 0:
        final_status = "rejected"
    elif license_status != "approved":
        final_status = "licence_review"

    _update(
        repository_id,
        status=final_status,
        stage=None,
        default_branch=metadata.default_branch,
        commit_hash=metadata.commit_hash,
        commit_date=metadata.commit_date,
        size_bytes=metadata.worktree_bytes,
        languages=summary.languages,
        files_total=summary.files_total,
        files_accepted=summary.files_accepted,
        files_rejected=summary.files_rejected,
        samples=summary.samples,
        token_estimate=summary.tokens,
        near_duplicates=summary.near_duplicates,
        sample_path=str(sample_path),
        notes=summary.notes,
        processed_at=utcnow(),
        error=None if summary.samples else "No usable samples were produced from this repository",
    )
    log_event(
        "Repository processing finished",
        source="ingestion",
        repository_id=repository_id,
        details={
            "status": final_status,
            "files_discovered": summary.files_discovered,
            "files_total": summary.files_total,
            "files_accepted": summary.files_accepted,
            "files_rejected": summary.files_rejected,
            "files_skipped_by_limit": summary.files_skipped_by_limit,
            "samples": summary.samples,
            "near_duplicates": summary.near_duplicates,
            "languages": summary.languages,
            "rejections": summary.rejection_counts,
            "license_status": license_status,
            "storage_bytes": summary.storage_bytes,
            "notes": summary.notes,
            "clone": clone_info or {},
        },
    )
    context.progress(100.0, "Repository import complete")
    return {
        "repository_id": repository_id,
        "name": name,
        "status": final_status,
        "files_total": summary.files_total,
        "files_accepted": summary.files_accepted,
        "files_rejected": summary.files_rejected,
        "files_skipped_by_limit": summary.files_skipped_by_limit,
        "samples": summary.samples,
        "license_status": license_status,
        "notes": summary.notes,
        "clone": clone_info or {},
    }


def run_import(context: JobContext, repository_id: str) -> dict:
    settings = get_settings()
    with SessionLocal() as session:
        repository = session.get(Repository, repository_id)
        if repository is None:
            raise ValueError("Repository record not found")
        url = repository.url

    source = validate_repository_url(url, settings)
    _update(repository_id, status="cloning", stage="queued", error=None, notes=None)
    context.progress(5.0, "Preparing clone (depth 1, no submodules)")

    _, clone_path = _prepare_directory(repository_id)
    free_bytes = shutil.disk_usage(settings.workspace_dir).free
    if free_bytes < settings.limits.min_free_disk_gb * 1024 * 1024 * 1024:
        reason = (
            f"Only {free_bytes / (1024 ** 3):.1f} GB free; the configured minimum is "
            f"{settings.limits.min_free_disk_gb} GB."
        )
        _fail(repository_id, "cloning", reason)
        raise ValueError(reason)

    try:
        with context.stage_gate("cloning", "Cloning repository"):
            _update(repository_id, status="cloning", stage="cloning")
            clone_path, metadata, clone_info = _clone_with_retries(context, source, clone_path)
        if metadata is None:
            reason = "Repository is empty (no commits); nothing can be imported."
            _clear_clone(clone_path)
            _update(
                repository_id,
                status="rejected",
                stage=None,
                error=reason,
                notes=reason,
                processed_at=utcnow(),
            )
            log_event(
                "Repository rejected because it is empty",
                source="ingestion",
                level="warning",
                repository_id=repository_id,
                details={"reason": reason},
            )
            context.progress(100.0, "Repository rejected: empty repository")
            return {"repository_id": repository_id, "status": "rejected", "reason": "empty_repository"}

        context.check_cancelled()
        context.progress(25.0, f"Verified clone at {metadata.commit_hash[:12]}")
        if metadata.worktree_bytes > settings.limits.max_repository_mb * 1024 * 1024:
            reason = (
                f"Repository working tree is {metadata.worktree_bytes / (1024 * 1024):.1f} MB, "
                f"above the configured {settings.limits.max_repository_mb} MB limit "
                f"(max_repository_mb={settings.limits.max_repository_mb})."
            )
            _clear_clone(clone_path)
            _update(
                repository_id,
                status="rejected",
                stage=None,
                size_bytes=metadata.worktree_bytes,
                error=reason,
                notes=reason,
                processed_at=utcnow(),
            )
            log_event(
                "Repository rejected for exceeding the size limit",
                source="ingestion",
                level="warning",
                repository_id=repository_id,
                details={"size_bytes": metadata.worktree_bytes, "limit_mb": settings.limits.max_repository_mb},
            )
            context.progress(100.0, "Repository rejected by size policy")
            return {"repository_id": repository_id, "status": "rejected", "reason": "size_limit"}
        _update(
            repository_id,
            default_branch=metadata.default_branch,
            commit_hash=metadata.commit_hash,
            commit_date=metadata.commit_date,
            size_bytes=metadata.worktree_bytes,
            last_activity_at=utcnow(),
        )
        return _process_clone(context, repository_id, clone_path, metadata=metadata, clone_info=clone_info)
    except JobCancelled:
        _update(repository_id, status="pending", stage=None, error="Import cancelled by owner")
        raise
    except (UnsafeSourceError, GitCommandError, ValueError) as exc:
        stage = getattr(exc, "stage", None) or "cloning"
        _fail(repository_id, stage, f"{type(exc).__name__}: {exc}")
        raise
    except Exception as exc:  # noqa: BLE001 - job boundary
        _fail(repository_id, "processing", f"{type(exc).__name__}: {exc}")
        raise


def run_reprocess(context: JobContext, repository_id: str) -> dict:
    settings = get_settings()
    root = repository_directory(settings, repository_id)
    clone_path = root / "repo"
    state = verify_clone(clone_path) if clone_path.exists() else None
    if state is None or not state.valid:
        log_event(
            "Clone missing or invalid; reprocessing by recloning",
            source="ingestion",
            repository_id=repository_id,
            level="warning",
            details={"reason": state.reason if state else "clone directory missing"},
        )
        return run_import(context, repository_id)
    _update(repository_id, status="inspecting", stage="inspecting", error=None)
    context.progress(20.0, "Re-inspecting existing clone")
    metadata = repository_metadata(clone_path)
    return _process_clone(context, repository_id, clone_path, metadata=metadata)


def recover_interrupted_imports() -> int:
    """Requeue imports interrupted by a restart, reusing verified clones when present."""

    settings = get_settings()
    runner = get_runner()
    requeued: list[tuple[str, str]] = []
    with SessionLocal() as session:
        repositories = session.scalars(
            select(Repository).where(Repository.status.in_(RECOVERABLE_REPOSITORY_STATES))
        ).all()
        for repository in repositories:
            if runner.find_active_repository_job(repository.id):
                continue
            repository.status = "pending"
            repository.stage = "queued"
            repository.error = "Recovered after server restart; import requeued automatically."
            repository.last_activity_at = utcnow()
            repository.updated_at = utcnow()
            requeued.append((repository.id, repository.name))
        if requeued:
            session.commit()
        stale_duplicates = session.scalars(
            select(Job).where(Job.status == "interrupted")
        ).all()
        duplicate_count = 0
        for job in stale_duplicates:
            repository_id = (job.params or {}).get("repository_id")
            if not repository_id:
                continue
            repository = session.get(Repository, repository_id)
            if repository is not None and repository.status in ("completed", "licence_review", "rejected"):
                job.message = "Superseded: repository already reached a terminal state"
                job.stage = "superseded"
                duplicate_count += 1
        if duplicate_count:
            session.commit()
    for repository_id, name in requeued:
        job_id = submit_import(repository_id)
        with SessionLocal() as session:
            repository = session.get(Repository, repository_id)
            if repository is not None:
                repository.import_job_id = job_id
                session.commit()
        log_event(
            "Import requeued after restart",
            source="ingestion",
            repository_id=repository_id,
            details={"name": name, "job_id": job_id},
        )
    if requeued or duplicate_count:
        log_event(
            "Restart recovery complete",
            source="ingestion",
            level="warning",
            details={"requeued": len(requeued), "superseded_jobs": duplicate_count},
        )
    return len(requeued)
