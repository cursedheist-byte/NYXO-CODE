"""Streaming, gradient-accumulated, restartable Phase 4 training."""

from __future__ import annotations

import json
import math
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch.nn.utils import clip_grad_norm_

from src.model import DecoderOnlyTransformer, ModelConfig
from src.model.training import build_batch, set_seed
from src.tokenizer import NyxoTokenizer

from .checkpointing import TrainingCheckpointManager
from .config import Phase4TrainingConfig, resolve_device
from .data.manifest import DatasetManifest, manifest_hash
from .data.splitting import SplitAssignment
from .data.streaming import TokenBatch, iter_token_batches
from .telemetry import TrainingTelemetry


@dataclass
class TrainingRunResult:
    run_id: str
    status: str
    completed: bool
    global_step: int
    epochs_completed: int
    tokens_seen: int
    train_loss_history: list[dict[str, float | int]]
    validation_loss_history: list[dict[str, float | int]]
    checkpoint_paths: list[str]
    resumed_from: str | None
    run_dir: str
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _atomic_json(path: Path, values: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(values, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _scheduler(
    optimizer: torch.optim.Optimizer,
    config: Phase4TrainingConfig,
    total_updates: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    if config.scheduler == "none":
        return None

    def schedule(step: int) -> float:
        if config.warmup_steps and step < config.warmup_steps:
            return float(step + 1) / config.warmup_steps
        remaining = max(total_updates - step, 0)
        decay_steps = max(total_updates - config.warmup_steps, 1)
        return max(0.0, remaining / decay_steps)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)


def _model_batch(
    batch: TokenBatch,
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return build_batch(
        [list(sequence) for sequence in batch.sequences],
        pad_token_id=pad_token_id,
        device=device,
    )


def _next_cursor(epoch: int, batch_index: int, total_batches: int) -> tuple[int, int]:
    next_batch = batch_index + 1
    if next_batch >= total_batches:
        return epoch + 1, 0
    return epoch, next_batch


def _manifest_metadata(manifest: DatasetManifest) -> dict[str, Any]:
    return {
        "manifest_id": manifest.manifest_id,
        "dataset_version": manifest.dataset_version,
        "manifest_hash": manifest_hash(manifest),
    }


def _write_result(run_dir: Path, result: TrainingRunResult) -> None:
    _atomic_json(run_dir / "run_summary.json", result.to_dict())


def run_training(
    *,
    manifest: DatasetManifest,
    processed_path: str | Path,
    split_assignment: SplitAssignment,
    tokenizer: NyxoTokenizer,
    model_config: ModelConfig,
    run_dir: str | Path,
    config: Phase4TrainingConfig,
    project_root: str | Path,
    run_id: str = "phase4-synthetic-run",
    resume_from: str | Path | None = None,
    max_updates: int | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> TrainingRunResult:
    """Run or resume a small training experiment from streamed processed JSONL.

    When ``should_stop`` is supplied it is polled before each training batch; a
    ``True`` result persists the current cursor and returns a cancelled run so
    the caller can resume later from the saved checkpoint.
    """

    started = time.perf_counter()
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    telemetry = TrainingTelemetry(run_path, terminal_logging=config.terminal_logging)
    checkpoint_manager = TrainingCheckpointManager(
        run_path,
        keep_last=config.keep_last_checkpoints,
        protected_paths=(Path(project_root) / "checkpoints/phase3_reference_model.pt",),
    )
    resumed_from = str(resume_from) if resume_from is not None else None
    checkpoints: list[str] = []
    train_history: list[dict[str, float | int]] = []
    validation_history: list[dict[str, float | int]] = []
    global_step = 0
    tokens_seen = 0
    epochs_completed = 0
    status = "failed"
    completed = False
    error_message: str | None = None

    try:
        manifest.validate(require_approved=True)
        manifest.verify_sources(project_root)
        split_assignment.validate()
        if split_assignment.manifest_id != manifest.manifest_id:
            raise ValueError("Split assignment manifest ID does not match dataset manifest")
        if split_assignment.dataset_version != manifest.dataset_version:
            raise ValueError("Split assignment dataset version does not match dataset manifest")
        if split_assignment.counts.get("train", 0) < 1:
            raise ValueError("Training split is empty")
        if split_assignment.counts.get("validation", 0) < 1:
            raise ValueError("Validation split is empty")

        resolved_config = model_config.resolve(
            tokenizer.vocab_size,
            tokenizer.special_token_id("<pad>"),
        )
        device = resolve_device(config.device)
        set_seed(config.seed)
        model = DecoderOnlyTransformer(resolved_config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        train_batches_per_epoch = math.ceil(
            split_assignment.counts["train"] / config.batch_size
        )
        updates_per_epoch = math.ceil(train_batches_per_epoch / config.gradient_accumulation_steps)
        total_updates = updates_per_epoch * config.epochs
        scheduler = _scheduler(optimizer, config, total_updates)
        state = {"epoch": 0, "batch_in_epoch": 0, "global_step": 0, "tokens_seen": 0}
        if resume_from is not None:
            state = checkpoint_manager.load(
                resume_from,
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                expected_manifest=_manifest_metadata(manifest),
                expected_preprocessing_version=manifest.preprocessing_version,
                expected_split_id=split_assignment.split_id,
                expected_training_config=config.to_dict(),
            )
            global_step = int(state["global_step"])
            tokens_seen = int(state["tokens_seen"])
            start_epoch = int(state["epoch"])
            start_batch = int(state["batch_in_epoch"])
        else:
            start_epoch = 0
            start_batch = 0

        pad_token_id = tokenizer.special_token_id("<pad>")
        for epoch in range(start_epoch, config.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            accumulated_loss = 0.0
            accumulated_batches = 0
            accumulated_tokens = 0
            batch_count = 0
            for batch in iter_token_batches(
                processed_path,
                split_assignment,
                "train",
                tokenizer,
                batch_size=config.batch_size,
                max_sequence_length=resolved_config.max_sequence_length,
            ):
                if epoch == start_epoch and batch_count < start_batch:
                    batch_count += 1
                    continue
                if should_stop is not None and should_stop():
                    checkpoint = checkpoint_manager.save(
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        state={
                            "epoch": epoch,
                            "batch_in_epoch": batch_count,
                            "global_step": global_step,
                            "tokens_seen": tokens_seen,
                        },
                        training_config=config.to_dict(),
                        manifest_metadata=_manifest_metadata(manifest),
                        preprocessing_version=manifest.preprocessing_version,
                        split_id=split_assignment.split_id,
                        run_id=run_id,
                    )
                    checkpoints.append(str(checkpoint))
                    telemetry.record_checkpoint(checkpoint, global_step)
                    telemetry.record_event(
                        "run_stopped",
                        status="cancelled",
                        epoch=epoch + 1,
                        step=global_step,
                    )
                    result = TrainingRunResult(
                        run_id,
                        "cancelled",
                        False,
                        global_step,
                        epochs_completed,
                        tokens_seen,
                        train_history,
                        validation_history,
                        checkpoints,
                        resumed_from,
                        str(run_path),
                    )
                    _write_result(run_path, result)
                    return result
                input_ids, targets, attention_mask = _model_batch(
                    batch, pad_token_id=pad_token_id, device=device
                )
                output = model(input_ids, targets=targets, attention_mask=attention_mask)
                assert output.loss is not None
                raw_loss = float(output.loss.item())
                (output.loss / config.gradient_accumulation_steps).backward()
                accumulated_loss += raw_loss
                accumulated_batches += 1
                accumulated_tokens += batch.token_count
                batch_count += 1
                is_update_boundary = (
                    accumulated_batches == config.gradient_accumulation_steps
                    or batch_count == train_batches_per_epoch
                )
                if not is_update_boundary:
                    continue
                if accumulated_batches < config.gradient_accumulation_steps:
                    scale = config.gradient_accumulation_steps / accumulated_batches
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(scale)
                clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                tokens_seen += accumulated_tokens
                train_loss = accumulated_loss / accumulated_batches
                accumulated_loss = 0.0
                accumulated_batches = 0
                accumulated_tokens = 0
                train_history.append({"epoch": epoch + 1, "step": global_step, "train_loss": train_loss})
                learning_rate = float(optimizer.param_groups[0]["lr"])
                telemetry.record_step(
                    epoch=epoch + 1,
                    step=global_step,
                    train_loss=train_loss,
                    learning_rate=learning_rate,
                    batch_size=config.batch_size,
                    tokens_processed=tokens_seen,
                )
                next_epoch, next_batch = _next_cursor(epoch, batch_count - 1, train_batches_per_epoch)
                if global_step % config.checkpoint_interval_steps == 0 or (
                    max_updates is not None and global_step >= max_updates
                ):
                    checkpoint = checkpoint_manager.save(
                        model=model,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        state={
                            "epoch": next_epoch,
                            "batch_in_epoch": next_batch,
                            "global_step": global_step,
                            "tokens_seen": tokens_seen,
                        },
                        training_config=config.to_dict(),
                        manifest_metadata=_manifest_metadata(manifest),
                        preprocessing_version=manifest.preprocessing_version,
                        split_id=split_assignment.split_id,
                        run_id=run_id,
                    )
                    checkpoints.append(str(checkpoint))
                    telemetry.record_checkpoint(checkpoint, global_step)
                if max_updates is not None and global_step >= max_updates:
                    status = "interrupted"
                    result = TrainingRunResult(
                        run_id,
                        status,
                        False,
                        global_step,
                        epochs_completed,
                        tokens_seen,
                        train_history,
                        validation_history,
                        checkpoints,
                        resumed_from,
                        str(run_path),
                    )
                    _write_result(run_path, result)
                    return result
            if batch_count != train_batches_per_epoch:
                raise ValueError(
                    f"Expected {train_batches_per_epoch} train batches, observed {batch_count}"
                )
            # Validation remains streamed; no complete validation corpus is
            # materialized in memory.
            validation_losses: list[float] = []
            model.eval()
            with torch.no_grad():
                for validation_batch in iter_token_batches(
                    processed_path,
                    split_assignment,
                    "validation",
                    tokenizer,
                    batch_size=config.batch_size,
                    max_sequence_length=resolved_config.max_sequence_length,
                ):
                    validation_input, validation_targets, validation_mask = _model_batch(
                        validation_batch, pad_token_id=pad_token_id, device=device
                    )
                    validation_output = model(
                        validation_input,
                        targets=validation_targets,
                        attention_mask=validation_mask,
                    )
                    assert validation_output.loss is not None
                    validation_losses.append(float(validation_output.loss.item()))
            if not validation_losses:
                raise ValueError("Validation split produced no batches")
            validation_loss = sum(validation_losses) / len(validation_losses)
            validation_history.append(
                {"epoch": epoch + 1, "step": global_step, "validation_loss": validation_loss}
            )
            telemetry.record_event(
                "validation",
                epoch=epoch + 1,
                step=global_step,
                validation_loss=validation_loss,
            )
            epochs_completed = epoch + 1
            start_batch = 0
            checkpoint = checkpoint_manager.save(
                model=model,
                tokenizer=tokenizer,
                optimizer=optimizer,
                scheduler=scheduler,
                state={
                    "epoch": epochs_completed,
                    "batch_in_epoch": 0,
                    "global_step": global_step,
                    "tokens_seen": tokens_seen,
                },
                training_config=config.to_dict(),
                manifest_metadata=_manifest_metadata(manifest),
                preprocessing_version=manifest.preprocessing_version,
                split_id=split_assignment.split_id,
                run_id=run_id,
            )
            checkpoints.append(str(checkpoint))
            telemetry.record_checkpoint(checkpoint, global_step)
        status = "completed"
        completed = True
    except Exception as exc:
        error_message = f"{type(exc).__name__}: {exc}"
        telemetry.record_error(exc, context="training_run")
        result = TrainingRunResult(
            run_id,
            status,
            False,
            global_step,
            epochs_completed,
            tokens_seen,
            train_history,
            validation_history,
            checkpoints,
            resumed_from,
            str(run_path),
            error_message,
        )
        _write_result(run_path, result)
        raise
    result = TrainingRunResult(
        run_id,
        status,
        completed,
        global_step,
        epochs_completed,
        tokens_seen,
        train_history,
        validation_history,
        checkpoints,
        resumed_from,
        str(run_path),
    )
    _write_result(run_path, result)
    telemetry.record_event("run_finished", status=status, elapsed_seconds=time.perf_counter() - started)
    return result
