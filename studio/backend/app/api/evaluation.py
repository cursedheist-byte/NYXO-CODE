"""Fixed-fixture evaluation endpoints with owner approval."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services import evaluation_service
from .serializers import evaluation_dict

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


class CreateEvaluationRequest(BaseModel):
    checkpoint_id: str
    fixture_set: str = "core_v1"
    tokenizer_artifact: str | None = None
    baseline_evaluation_id: str | None = None


class ApprovalRequest(BaseModel):
    reference: str
    note: str | None = None


@router.get("/fixtures")
def fixture_sets() -> dict[str, Any]:
    return {"items": evaluation_service.list_fixture_sets()}


@router.get("/categories")
def categories() -> dict[str, Any]:
    return {
        "items": [
            {
                "id": name,
                "measured": name != "unit_test_pass_rate",
                "note": (
                    "Executed in an isolated, resource-limited sandbox is not implemented; "
                    "this category is reported as not executed"
                    if name == "unit_test_pass_rate"
                    else "Measured with greedy generation, exact/prefix match, and Python AST syntax checks"
                ),
            }
            for name in evaluation_service.FIXTURE_CATEGORIES
        ]
    }


@router.get("")
def list_evaluations() -> dict[str, Any]:
    return {"items": evaluation_service.list_evaluations()}


@router.post("")
def create_evaluation(request: CreateEvaluationRequest) -> dict[str, Any]:
    try:
        evaluation = evaluation_service.create_evaluation(
            checkpoint_id=request.checkpoint_id,
            fixture_set=request.fixture_set,
            tokenizer_artifact=request.tokenizer_artifact,
            baseline_evaluation_id=request.baseline_evaluation_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return evaluation_dict(evaluation)


@router.get("/{evaluation_id}")
def evaluation_detail(evaluation_id: str) -> dict[str, Any]:
    try:
        evaluation = evaluation_service.get_evaluation(evaluation_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return evaluation_dict(evaluation, include_results=True)


@router.post("/{evaluation_id}/approve")
def approve(evaluation_id: str, request: ApprovalRequest) -> dict[str, Any]:
    try:
        evaluation = evaluation_service.approve_evaluation(
            evaluation_id,
            reference=request.reference,
            note=request.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return evaluation_dict(evaluation)