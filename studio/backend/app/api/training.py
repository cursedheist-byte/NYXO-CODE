"""Training preflight, approval-gated run creation, and live monitoring."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..services import training_service
from ..services.monitor import hardware_snapshot
from .serializers import training_run_dict

router = APIRouter(prefix="/api/training", tags=["training"])


class TrainingRequest(BaseModel):
    name: str
    objective: str = "causal_pretraining"
    dataset_id: str
    model_config_path: str
    tokenizer_artifact: str | None = None
    training: dict[str, Any] = Field(default_factory=dict)
    resume_from: str | None = None


class CreateRunRequest(TrainingRequest):
    approved: bool = False
    owner_approval_reference: str = ""
    preflight_hash: str = ""


class StopRequest(BaseModel):
    reason: str = "Stopped by owner"


@router.get("/models")
def model_configs() -> dict[str, Any]:
    return {"items": training_service.list_model_configs()}


@router.get("/objectives")
def objectives() -> dict[str, Any]:
    return {
        "items": [
            {
                "id": objective,
                "description": description,
                "blocked": objective in training_service.BLOCKED_OBJECTIVES,
            }
            for objective, description in training_service.OBJECTIVES.items()
        ]
    }


@router.get("/hardware")
def hardware() -> dict[str, Any]:
    return hardware_snapshot()


@router.post("/preflight")
def preflight(request: TrainingRequest) -> dict[str, Any]:
    try:
        return training_service.training_preflight(request.model_dump())
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/runs")
def create_run(request: CreateRunRequest) -> dict[str, Any]:
    try:
        payload = {
            "name": request.name,
            "objective": request.objective,
            "dataset_id": request.dataset_id,
            "model_config_path": request.model_config_path,
            "tokenizer_artifact": request.tokenizer_artifact,
            "training": request.training,
            "resume_from": request.resume_from,
        }
        run = training_service.create_training_run(
            payload,
            approved=request.approved,
            owner_approval_reference=request.owner_approval_reference,
            preflight_hash=request.preflight_hash,
        )
    except (ValueError, OSError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"run": training_run_dict(run)}


@router.get("/runs")
def list_runs() -> dict[str, Any]:
    return {"items": training_service.list_runs()}


@router.get("/runs/{run_id}")
def run_detail(run_id: str) -> dict[str, Any]:
    try:
        run = training_service.get_run(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return training_run_dict(run)


@router.get("/runs/{run_id}/status")
def run_status(run_id: str) -> dict[str, Any]:
    try:
        return training_service.run_status(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/runs/{run_id}/stop")
def stop_run(run_id: str, request: StopRequest) -> dict[str, Any]:
    try:
        return training_service.request_stop(run_id, reason=request.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/history")
def history(
    run_id: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
) -> dict[str, Any]:
    items = training_service.list_runs()
    if run_id:
        items = [item for item in items if item["id"] == run_id]
    return {"items": items[:limit]}