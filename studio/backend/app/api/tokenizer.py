"""Tokenizer inspection, dataset measurements, and candidate experiments."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..services import tokenizer_service
from ..services.jobs import get_runner

router = APIRouter(prefix="/api/tokenizer", tags=["tokenizer"])


class PreviewRequest(BaseModel):
    text: str
    artifact: str | None = None


class CandidateRequest(BaseModel):
    vocab_size: int = Field(ge=512, le=65536)
    dataset_id: str


class CandidateApprovalRequest(BaseModel):
    reference: str
    note: str | None = None


@router.get("")
def overview() -> dict[str, Any]:
    try:
        return tokenizer_service.tokenizer_overview()
    except (OSError, ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/preview")
def preview(request: PreviewRequest) -> dict[str, Any]:
    try:
        return tokenizer_service.preview_tokenization(request.text, request.artifact)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/dataset/{dataset_id}")
def dataset_report(dataset_id: str) -> dict[str, Any]:
    try:
        return tokenizer_service.dataset_token_report(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/candidates")
def candidates() -> dict[str, Any]:
    return {
        "items": tokenizer_service.list_candidates(),
        "note": (
            "Candidates are experiments; the active tokenizer is never replaced automatically"
        ),
    }


@router.post("/candidates")
def create_candidate(request: CandidateRequest) -> dict[str, Any]:
    try:
        candidate = tokenizer_service.create_candidate_record(
            vocab_size=request.vocab_size,
            dataset_id=request.dataset_id,
        )
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job_id = get_runner().submit(
        "train_tokenizer_candidate",
        {"candidate_id": candidate.id},
        lambda context: tokenizer_service.run_candidate_training(context, candidate.id),
    )
    return {
        "candidate": {
            "id": candidate.id,
            "vocab_size": candidate.vocab_size,
            "status": candidate.status,
            "statistics": candidate.statistics,
            "created_at": candidate.created_at,
        },
        "job_id": job_id,
    }


@router.get("/candidates/{candidate_id}")
def candidate_detail(candidate_id: str) -> dict[str, Any]:
    try:
        candidate = tokenizer_service.get_candidate(candidate_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "id": candidate.id,
        "vocab_size": candidate.vocab_size,
        "status": candidate.status,
        "artifact_path": candidate.artifact_path,
        "statistics": candidate.statistics,
        "error": candidate.error,
        "created_at": candidate.created_at,
        "completed_at": candidate.completed_at,
    }


@router.post("/candidates/{candidate_id}/approve")
def approve_candidate(candidate_id: str, request: CandidateApprovalRequest) -> dict[str, Any]:
    try:
        tokenizer_service.approve_candidate(
            candidate_id,
            reference=request.reference,
            note=request.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"candidate_id": candidate_id, "status": "approved_for_explicit_use"}
