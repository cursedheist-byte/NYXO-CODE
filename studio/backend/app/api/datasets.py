"""Dataset build, versioning, review, and export endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import func

from ..config import get_settings
from ..db import SessionLocal
from ..models import Dataset
from ..services.dataset_service import (
    DATASET_CATEGORIES,
    compare_datasets,
    create_dataset_record,
    dataset_records,
    dataset_rejected_records,
    export_dataset,
    freeze_dataset,
    get_dataset,
    run_dataset_build,
)
from ..services.jobs import get_runner
from .serializers import dataset_dict

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


class DatasetBuildRequest(BaseModel):
    name: str
    repository_ids: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    seed: int = 1337
    near_duplicate_threshold: float = 0.90
    exclude_exact_duplicates: bool = True
    exclude_near_duplicates: bool = True
    max_sample_tokens: int = 256
    owner_approval_reference: str
    notes: str | None = None
    prevent_source_leakage: bool | None = None
    require_source_isolation: bool | None = None


class FreezeRequest(BaseModel):
    reference: str
    note: str | None = None


@router.get("")
def list_datasets(
    status: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    with SessionLocal() as session:
        query = session.query(Dataset)
        if status:
            query = query.filter(Dataset.status == status)
        total = query.with_entities(func.count(Dataset.id)).scalar() or 0
        rows = query.order_by(Dataset.created_at.desc()).offset(offset).limit(limit).all()
        return {
            "total": int(total),
            "limit": limit,
            "offset": offset,
            "categories": list(DATASET_CATEGORIES),
            "items": [dataset_dict(row) for row in rows],
        }


@router.post("")
def build_dataset(request: DatasetBuildRequest) -> dict[str, Any]:
    if not request.repository_ids:
        raise HTTPException(status_code=400, detail="Select at least one approved repository")
    if abs(request.train_ratio + request.validation_ratio + request.test_ratio - 1.0) > 1e-8:
        raise HTTPException(status_code=400, detail="Split ratios must sum to 1")
    if not 0 < request.train_ratio <= 1:
        raise HTTPException(status_code=400, detail="Train ratio must be between 0 and 1")
    if not 0 < request.max_sample_tokens <= 8192:
        raise HTTPException(status_code=400, detail="max_sample_tokens is out of range")
    try:
        dataset = create_dataset_record(
            name=request.name.strip(),
            repository_ids=request.repository_ids,
            languages=request.languages,
            categories=request.categories,
            train_ratio=request.train_ratio,
            validation_ratio=request.validation_ratio,
            test_ratio=request.test_ratio,
            seed=request.seed,
            near_duplicate_threshold=request.near_duplicate_threshold,
            exclude_exact_duplicates=request.exclude_exact_duplicates,
            exclude_near_duplicates=request.exclude_near_duplicates,
            max_sample_tokens=request.max_sample_tokens,
            owner_approval_reference=request.owner_approval_reference,
            notes=request.notes,
            prevent_source_leakage=request.prevent_source_leakage,
            require_source_isolation=request.require_source_isolation,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job_id = get_runner().submit(
        "build_dataset",
        {"dataset_id": dataset.id},
        lambda context: run_dataset_build(context, dataset.id),
    )
    return {"dataset": dataset_dict(dataset), "job_id": job_id}


@router.get("/compare")
def compare(first: str, second: str) -> dict[str, Any]:
    try:
        return compare_datasets(first, second)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{dataset_id}")
def dataset_detail(dataset_id: str) -> dict[str, Any]:
    try:
        dataset = get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return dataset_dict(dataset, include_statistics=True)


@router.get("/{dataset_id}/records")
def records(
    dataset_id: str,
    split: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    if split and split not in {"train", "validation", "test"}:
        raise HTTPException(status_code=400, detail="split must be train, validation, or test")
    try:
        return dataset_records(dataset_id, split=split, limit=limit, offset=offset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{dataset_id}/rejections")
def rejections(
    dataset_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    try:
        return dataset_rejected_records(dataset_id, limit=limit, offset=offset)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{dataset_id}/freeze")
def freeze(dataset_id: str, request: FreezeRequest) -> dict[str, Any]:
    try:
        dataset = freeze_dataset(dataset_id, reference=request.reference, note=request.note)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return dataset_dict(dataset, include_statistics=True)


@router.get("/{dataset_id}/export")
def export(dataset_id: str) -> FileResponse:
    try:
        dataset = get_dataset(dataset_id)
        path = export_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    settings = get_settings()
    path.resolve().relative_to(settings.workspace_dir.resolve())
    return FileResponse(
        path,
        media_type="application/zip",
        filename=f"{dataset.label}.zip",
    )