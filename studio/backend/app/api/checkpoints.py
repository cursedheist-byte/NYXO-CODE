"""Checkpoint inspection, verification, resume metadata, and promotion."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..services import checkpoint_service

router = APIRouter(prefix="/api/checkpoints", tags=["checkpoints"])


class PromoteRequest(BaseModel):
    reference: str
    note: str | None = None


@router.get("")
def list_all(run_id: str | None = None) -> dict[str, Any]:
    return {"items": checkpoint_service.list_checkpoints(run_id)}


@router.get("/{checkpoint_id}")
def detail(checkpoint_id: str) -> dict[str, Any]:
    try:
        return checkpoint_service.checkpoint_details(checkpoint_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{checkpoint_id}/verify")
def verify(checkpoint_id: str) -> dict[str, Any]:
    try:
        return checkpoint_service.verify_checkpoint(checkpoint_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{checkpoint_id}/resume-info")
def resume_info(checkpoint_id: str) -> dict[str, Any]:
    try:
        return checkpoint_service.resume_metadata(checkpoint_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/{checkpoint_id}/promote")
def promote(checkpoint_id: str, request: PromoteRequest) -> dict[str, Any]:
    try:
        checkpoint = checkpoint_service.promote_checkpoint(
            checkpoint_id,
            reference=request.reference,
            note=request.note,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    from .serializers import checkpoint_dict

    return checkpoint_dict(checkpoint, metadata=True)