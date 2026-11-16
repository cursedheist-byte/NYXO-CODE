"""Studio settings inspection and updates."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..config import (
    EvaluationSettings,
    Limits,
    ProcessingSettings,
    TrainingSettings,
    get_settings,
    update_settings,
)

router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsUpdateRequest(BaseModel):
    limits: dict[str, Any] = Field(default_factory=dict)
    processing: dict[str, Any] = Field(default_factory=dict)
    training: dict[str, Any] = Field(default_factory=dict)
    evaluation: dict[str, Any] = Field(default_factory=dict)
    allow_local_imports: bool | None = None


def _limits(current: Limits, values: dict[str, Any]) -> Limits:
    allowed = set(Limits.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown limits fields: {', '.join(sorted(unknown))}")
    return replace(current, **values)


def _processing(current: ProcessingSettings, values: dict[str, Any]) -> ProcessingSettings:
    allowed = set(ProcessingSettings.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown processing fields: {', '.join(sorted(unknown))}")
    for key in ("exclude_globs", "exclude_suffixes", "sensitive_filenames", "sensitive_suffixes"):
        if key in values and isinstance(values[key], list):
            values[key] = tuple(values[key])
    return replace(current, **values)


def _training(current: TrainingSettings, values: dict[str, Any]) -> TrainingSettings:
    allowed = set(TrainingSettings.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown training fields: {', '.join(sorted(unknown))}")
    if "protected_checkpoints" in values and isinstance(values["protected_checkpoints"], list):
        values["protected_checkpoints"] = tuple(values["protected_checkpoints"])
    return replace(current, **values)


def _evaluation(current: EvaluationSettings, values: dict[str, Any]) -> EvaluationSettings:
    allowed = set(EvaluationSettings.__dataclass_fields__)
    unknown = set(values) - allowed
    if unknown:
        raise ValueError(f"Unknown evaluation fields: {', '.join(sorted(unknown))}")
    return replace(current, **values)


@router.get("")
def settings() -> dict[str, Any]:
    return get_settings().public_dict()


INGESTION_FIELDS = [
    {
        "key": "max_concurrent_jobs",
        "label": "Concurrent imports",
        "group": "Concurrency",
        "unit": "jobs",
        "default": 2,
        "recommended": 3,
        "description": "Repository imports that can be active at once. Imports waiting on a stage do not block other stages indefinitely.",
        "min": 1,
        "max": 8,
    },
    {
        "key": "max_concurrent_clones",
        "label": "Concurrent Git clones",
        "group": "Concurrency",
        "unit": "workers",
        "default": 1,
        "recommended": 1,
        "description": "Parallel Git clone subprocesses. Keep at 1 on a home connection to avoid saturating bandwidth.",
        "min": 1,
        "max": 8,
    },
    {
        "key": "max_concurrent_inspections",
        "label": "Concurrent licence inspections",
        "group": "Concurrency",
        "unit": "workers",
        "default": 2,
        "recommended": 2,
        "description": "Parallel licence/metadata inspections after cloning.",
        "min": 1,
        "max": 8,
    },
    {
        "key": "max_concurrent_processing",
        "label": "Concurrent file processors",
        "group": "Concurrency",
        "unit": "workers",
        "default": 2,
        "recommended": 2,
        "description": "Parallel repository scanners. Each scans one file at a time and streams metadata instead of loading the repo into RAM.",
        "min": 1,
        "max": 8,
    },
    {
        "key": "max_repository_mb",
        "label": "Max repository size",
        "group": "Size limits",
        "unit": "MB",
        "default": 300,
        "recommended": 1024,
        "description": "Working-tree size after a shallow clone. The exact limit is reported when a repository is rejected.",
        "min": 1,
        "max": 4096,
    },
    {
        "key": "max_file_kb",
        "label": "Max individual file size",
        "group": "Size limits",
        "unit": "KB",
        "default": 512,
        "recommended": 1024,
        "description": "Files above this size are rejected individually with reason 'too_large'; the rest of the repository still proceeds.",
        "min": 16,
        "max": 16384,
    },
    {
        "key": "max_files_per_repository",
        "label": "Max files per repository",
        "group": "Size limits",
        "unit": "files",
        "default": 20000,
        "recommended": 100000,
        "description": "Cap on inspected files. When hit, the repository completes with a note stating exactly how many eligible files were skipped.",
        "min": 1,
        "max": 200000,
    },
    {
        "key": "max_processing_storage_mb",
        "label": "Max processing storage",
        "group": "Size limits",
        "unit": "MB",
        "default": 4096,
        "recommended": 8192,
        "description": "Total workspace storage for clones and samples. New imports are rejected before writing beyond this cap.",
        "min": 64,
        "max": 102400,
    },
    {
        "key": "max_total_samples",
        "label": "Max samples per repository",
        "group": "Size limits",
        "unit": "samples",
        "default": 200000,
        "recommended": 200000,
        "description": "Sample-writing stops at this count and records a limit note instead of silently truncating.",
        "min": 1,
        "max": 2000000,
    },
    {
        "key": "clone_timeout_seconds",
        "label": "Clone timeout",
        "group": "Timeouts and retries",
        "unit": "seconds",
        "default": 900,
        "recommended": 900,
        "description": "A clone exceeding this is killed and the job fails with the exit code and timeout reason.",
        "min": 30,
        "max": 7200,
    },
    {
        "key": "processing_timeout_seconds",
        "label": "Processing timeout",
        "group": "Timeouts and retries",
        "unit": "seconds",
        "default": 1800,
        "recommended": 1800,
        "description": "Maximum time without a heartbeat in inspection or processing before the job is marked failed as stalled.",
        "min": 60,
        "max": 14400,
    },
    {
        "key": "retry_limit",
        "label": "Automatic clone retries",
        "group": "Timeouts and retries",
        "unit": "retries",
        "default": 2,
        "recommended": 2,
        "description": "Transient network clone failures are retried this many times. Authentication and not-found errors are never retried.",
        "min": 0,
        "max": 5,
    },
    {
        "key": "auto_retry",
        "label": "Auto-retry transient jobs",
        "group": "Timeouts and retries",
        "unit": "toggle",
        "default": False,
        "recommended": True,
        "description": "Reserved for background retries of transient failures. Restart recovery always requeues interrupted imports.",
        "min": None,
        "max": None,
    },
    {
        "key": "max_sample_chars",
        "label": "Max sample characters",
        "group": "Processing",
        "unit": "characters",
        "default": 4000,
        "recommended": 8000,
        "description": "Chunk size used when writing training samples.",
        "min": 200,
        "max": 100000,
    },
    {
        "key": "max_directory_depth",
        "label": "Max directory depth",
        "group": "Processing",
        "unit": "levels",
        "default": 32,
        "recommended": 32,
        "description": "Deeper paths are rejected with reason 'path_too_deep' rather than being followed.",
        "min": 1,
        "max": 256,
    },
    {
        "key": "min_free_disk_gb",
        "label": "Minimum free disk",
        "group": "Processing",
        "unit": "GB",
        "default": 5,
        "recommended": 10,
        "description": "Imports are refused when free disk falls below this threshold.",
        "min": 0,
        "max": 1000,
    },
]


@router.get("/ingestion")
def ingestion_settings() -> dict[str, Any]:
    current = get_settings().limits
    return {
        "items": [
            {**field, "value": getattr(current, field["key"])} for field in INGESTION_FIELDS
        ],
        "recommended_profile": "RTX 5070 / 24 GB RAM / local loopback Studio",
        "note": "Concurrency and stage gate changes apply immediately; no restart is required.",
    }


@router.put("")
def update(request: SettingsUpdateRequest) -> dict[str, Any]:
    current = get_settings()
    try:
        settings = update_settings(
            limits=_limits(current.limits, dict(request.limits)),
            processing=_processing(current.processing, dict(request.processing)),
            training=_training(current.training, dict(request.training)),
            evaluation=_evaluation(current.evaluation, dict(request.evaluation)),
            allow_local_imports=request.allow_local_imports,
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from ..services.jobs import get_runner

    get_runner().reconfigure()
    return settings.public_dict()