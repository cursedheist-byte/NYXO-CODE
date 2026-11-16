"""API serializers for persisted studio records."""

from __future__ import annotations

from typing import Any

from ..models import Checkpoint, Dataset, Evaluation, Repository, TrainingRun


def repository_dict(repository: Repository) -> dict[str, Any]:
    return {
        "id": repository.id,
        "url": repository.url,
        "name": repository.name,
        "source_kind": repository.source_kind,
        "status": repository.status,
        "default_branch": repository.default_branch,
        "commit_hash": repository.commit_hash,
        "commit_date": repository.commit_date,
        "size_bytes": repository.size_bytes,
        "languages": repository.languages or {},
        "license": {
            "name": repository.license_name,
            "spdx": repository.license_spdx,
            "status": repository.license_status,
            "path": repository.license_path,
            "source": repository.license_source,
            "sha256": repository.license_sha256,
            "auto": repository.license_auto,
            "note": repository.license_review_note,
            "reviewed_at": repository.license_reviewed_at,
        },
        "files_total": repository.files_total,
        "files_accepted": repository.files_accepted,
        "files_rejected": repository.files_rejected,
        "samples": repository.samples,
        "token_estimate": repository.token_estimate,
        "near_duplicates": repository.near_duplicates,
        "excluded": repository.excluded,
        "error": repository.error,
        "stage": repository.stage,
        "notes": repository.notes,
        "last_activity_at": repository.last_activity_at,
        "import_job_id": repository.import_job_id,
        "created_at": repository.created_at,
        "updated_at": repository.updated_at,
        "processed_at": repository.processed_at,
    }


def dataset_dict(dataset: Dataset, *, include_statistics: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": dataset.id,
        "name": dataset.name,
        "version": dataset.version,
        "label": dataset.label,
        "status": dataset.status,
        "source_repository_ids": dataset.source_repository_ids or [],
        "records": dataset.records,
        "tokens": dataset.tokens,
        "splits": {
            "train": dataset.train_count,
            "validation": dataset.validation_count,
            "test": dataset.test_count,
        },
        "split_audit": (dataset.statistics or {}).get("split_audit"),
        "max_sample_tokens": dataset.max_sample_tokens,
        "content_hash": dataset.content_hash,
        "owner_approval_reference": dataset.owner_approval_reference,
        "error": dataset.error,
        "created_at": dataset.created_at,
        "updated_at": dataset.updated_at,
        "frozen_at": dataset.frozen_at,
        "config": dataset.config or {},
        "license_manifest": dataset.license_manifest or {},
    }
    if include_statistics:
        payload["statistics"] = dataset.statistics or {}
    return payload


def training_run_dict(run: TrainingRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "name": run.name,
        "objective": run.objective,
        "status": run.status,
        "model_config_path": run.model_config_path,
        "model_config": run.model_config,
        "training_config": run.training_config,
        "dataset_id": run.dataset_id,
        "tokenizer_artifact": run.tokenizer_artifact,
        "job_id": run.job_id,
        "resume_from": run.resume_from,
        "resume_of": run.resume_of,
        "run_dir": run.run_dir,
        "approved_by": run.approved_by,
        "approved_at": run.approved_at,
        "config_hash": run.config_hash,
        "current_step": run.current_step,
        "tokens_seen": run.tokens_seen,
        "latest_loss": run.latest_loss,
        "latest_val_loss": run.latest_val_loss,
        "throughput": run.throughput,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "error": run.error,
        "stop_reason": run.stop_reason,
    }


def checkpoint_dict(checkpoint: Checkpoint, *, metadata: bool = False) -> dict[str, Any]:
    payload = {
        "id": checkpoint.id,
        "run_id": checkpoint.run_id,
        "path": checkpoint.path,
        "step": checkpoint.step,
        "sha256": checkpoint.sha256,
        "size_bytes": checkpoint.size_bytes,
        "kind": checkpoint.kind,
        "verified": checkpoint.verified,
        "promoted": checkpoint.promoted,
        "created_at": checkpoint.created_at,
    }
    if metadata:
        payload["metadata"] = checkpoint.checkpoint_metadata
    return payload


def evaluation_dict(evaluation: Evaluation, *, include_results: bool = False) -> dict[str, Any]:
    payload = {
        "id": evaluation.id,
        "checkpoint_id": evaluation.checkpoint_id,
        "checkpoint_path": evaluation.checkpoint_path,
        "fixture_set": evaluation.fixture_set,
        "status": evaluation.status,
        "owner_approved": evaluation.owner_approved,
        "baseline_evaluation_id": evaluation.baseline_evaluation_id,
        "baseline_delta": evaluation.baseline_delta,
        "validation_loss": (evaluation.results or {}).get("validation_loss"),
        "exact_match_rate": (evaluation.results or {}).get("exact_match_rate"),
        "syntax_rate": (evaluation.results or {}).get("syntax_rate"),
        "thresholds": (evaluation.results or {}).get("thresholds"),
        "contamination": (evaluation.results or {}).get("contamination"),
        "created_at": evaluation.created_at,
        "completed_at": evaluation.completed_at,
        "error": evaluation.error,
    }
    if include_results:
        payload["results"] = evaluation.results or {}
    return payload