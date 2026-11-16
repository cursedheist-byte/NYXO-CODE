from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from src.training import Phase4TrainingConfig, run_training
from src.training.checkpointing import (
    CheckpointCompatibilityError,
    CheckpointIntegrityError,
    TrainingCheckpointManager,
)
from src.training.data.manifest import manifest_hash
from src.training.data.streaming import iter_token_batches
from src.training.storage import build_storage_report, estimate_processed_size


def _config() -> Phase4TrainingConfig:
    return Phase4TrainingConfig(
        epochs=2,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=0.002,
        weight_decay=0.0,
        checkpoint_interval_steps=1,
        keep_last_checkpoints=20,
        scheduler="linear",
        seed=41,
        device="cpu",
        terminal_logging=False,
    )


def _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config):
    processed, _, _, _, split = prepared_phase4_data
    return {
        "manifest": phase4_manifest,
        "processed_path": processed,
        "split_assignment": split,
        "tokenizer": phase4_tokenizer,
        "model_config": tiny_phase4_model_config,
        "config": _config(),
        "project_root": Path(__file__).resolve().parents[2],
    }


def _load_model_state(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return payload["model_state_dict"]


def test_training_pipeline_streams_and_saves_restartable_state(
    tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config
) -> None:
    kwargs = _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config)
    result = run_training(**kwargs, run_dir=tmp_path / "complete", run_id="complete")
    assert result.completed is True
    assert result.global_step == 6
    assert result.epochs_completed == 2
    assert result.checkpoint_paths
    checkpoint = Path(result.checkpoint_paths[-1])
    assert checkpoint.is_file()
    assert checkpoint.with_suffix(checkpoint.suffix + ".sha256").is_file()
    summary = json.loads((tmp_path / "complete" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert (tmp_path / "complete" / "metrics.jsonl").is_file()
    assert (tmp_path / "complete" / "events.jsonl").is_file()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["metadata"]["manifest"]["manifest_hash"] == manifest_hash(phase4_manifest)
    assert payload["metadata"]["state"]["global_step"] == 6
    assert payload["scheduler_state_dict"] is not None
    assert "rng_state" in payload


def test_interrupted_resume_matches_uninterrupted_model(
    tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config
) -> None:
    kwargs = _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config)
    complete = run_training(**kwargs, run_dir=tmp_path / "complete", run_id="complete")
    interrupted = run_training(
        **kwargs,
        run_dir=tmp_path / "resumed",
        run_id="resumed",
        max_updates=2,
    )
    assert interrupted.status == "interrupted"
    assert interrupted.completed is False
    resume_checkpoint = Path(interrupted.checkpoint_paths[-1])
    resumed = run_training(
        **kwargs,
        run_dir=tmp_path / "resumed",
        run_id="resumed",
        resume_from=resume_checkpoint,
    )
    assert resumed.completed is True
    assert resumed.global_step == complete.global_step == 6
    complete_state = _load_model_state(complete.checkpoint_paths[-1])
    resumed_state = _load_model_state(resumed.checkpoint_paths[-1])
    assert complete_state.keys() == resumed_state.keys()
    assert all(torch.equal(complete_state[key], resumed_state[key]) for key in complete_state)


def test_checkpoint_integrity_and_compatibility_are_enforced(
    tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config
) -> None:
    kwargs = _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config)
    result = run_training(**kwargs, run_dir=tmp_path / "run", run_id="run", max_updates=1)
    checkpoint = Path(result.checkpoint_paths[-1])
    manager = TrainingCheckpointManager(tmp_path / "verify", keep_last=1)
    with pytest.raises(CheckpointIntegrityError):
        manager.verify_integrity(tmp_path / "missing.pt")

    tampered = tmp_path / "tampered.pt"
    tampered.write_bytes(checkpoint.read_bytes() + b"tampered")
    tampered.with_suffix(tampered.suffix + ".sha256").write_text(
        checkpoint.with_suffix(checkpoint.suffix + ".sha256").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointIntegrityError, match="hash mismatch"):
        manager.verify_integrity(tampered)

    incompatible_config = _config()
    incompatible_config = Phase4TrainingConfig(
        **{**incompatible_config.to_dict(), "learning_rate": 0.001}
    )
    with pytest.raises(CheckpointCompatibilityError, match="training configuration"):
        run_training(
            **{**kwargs, "config": incompatible_config},
            run_dir=tmp_path / "incompatible-run",
            run_id="incompatible-run",
            resume_from=checkpoint,
        )


def test_checkpoint_retention_keeps_latest_valid_checkpoint(
    tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config
) -> None:
    kwargs = _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config)
    config = Phase4TrainingConfig(**{**_config().to_dict(), "epochs": 1, "keep_last_checkpoints": 1})
    result = run_training(
        **{**kwargs, "config": config},
        run_dir=tmp_path / "retained",
        run_id="retained",
    )
    checkpoint_files = sorted((tmp_path / "retained").glob("checkpoint_step_*.pt"))
    assert len(checkpoint_files) == 1
    assert checkpoint_files[0].with_suffix(checkpoint_files[0].suffix + ".sha256").is_file()
    assert Path(result.checkpoint_paths[-1]).is_file()


def test_failed_run_records_error_event(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config) -> None:
    processed, _, _, _, split = prepared_phase4_data
    kwargs = _run_kwargs(tmp_path, prepared_phase4_data, phase4_manifest, phase4_tokenizer, tiny_phase4_model_config)
    with pytest.raises(FileNotFoundError):
        run_training(
            **{**kwargs, "processed_path": processed.with_name("missing.jsonl")},
            run_dir=tmp_path / "failed",
            run_id="failed",
        )
    summary = json.loads((tmp_path / "failed" / "run_summary.json").read_text(encoding="utf-8"))
    events = (tmp_path / "failed" / "events.jsonl").read_text(encoding="utf-8")
    assert summary["status"] == "failed"
    assert summary["error"].startswith("FileNotFoundError")
    assert '"event": "error"' in events


def test_storage_report_measures_fixture_and_free_space(tmp_path, prepared_phase4_data) -> None:
    processed, _, _, _, _ = prepared_phase4_data
    report = build_storage_report(
        raw_path=processed,
        processed_path=processed,
        checkpoint_path=tmp_path / "checkpoints",
        cache_path=tmp_path / "cache",
        generated_at_utc="2026-11-03T00:00:00+00:00",
    )
    assert report.raw_bytes > 0
    assert report.processed_bytes == report.raw_bytes
    assert report.checkpoint_bytes == 0
    assert report.free_bytes_on_raw_volume is not None
    assert estimate_processed_size(processed, 16, 16) >= report.raw_bytes
