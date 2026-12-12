"""Training loop for the modern decoder-only model.

This replaces the Phase-7 trainer with the pieces that are required to
train a model an order of magnitude larger on a single consumer GPU:

* **bf16 autocast** — matmuls run in bf16 on the tensor cores while the
  loss and the norm reductions stay in fp32;
* **gradient accumulation** — an effective batch can be far larger than the
  number of sequences that fit in memory at once;
* **gradient checkpointing** — block activations are recomputed in the
  backward pass instead of being stored;
* **cosine schedule with warmup** — the standard decay for LLM pretraining;
* **bf16 checkpoints with separate optimizer state** — a 300M model costs
  0.6 GB per weight save instead of 3.6 GB;
* **resumable state** — step, token count, optimiser state, scheduler state
  and the RNG are all restored, so an interrupted run continues rather than
  restarts.

Every event is written as one JSON object per line to the run log, matching
the telemetry convention used by the Phase-7 scripts so that the existing
log parsers keep working.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
import inspect
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import nn

from ...model.modern.checkpoint import (
    ModernCheckpointMetadata,
    checkpoint_digest,
    load_modern_checkpoint,
    save_modern_checkpoint,
)
from ...model.modern.transformer import ModernDecoderOnlyTransformer


@dataclass
class TrainingConfig:
    """Every knob of a training run, serialisable into the run directory."""

    run_id: str
    output_dir: str
    learning_rate: float = 3e-4
    min_learning_rate_ratio: float = 0.1
    warmup_steps: int = 500
    total_steps: int = 10_000
    max_tokens_per_batch: int = 16_384
    max_records_per_batch: int = 128
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    precision: str = "bf16"
    #: ``adamw`` (default, fused, 8 bytes of state per parameter) or
    #: ``adafactor`` (factored second moment, effectively constant state).
    #: AdamW state for a 1.6 B model is 12.6 GB and cannot fit in a 12 GB
    #: card; Adafactor state is a few megabytes, which is what makes a 1B
    #: model trainable on this hardware at all.
    optimizer: str = "adamw"
    #: Wrap the model in ``torch.compile``. Off by default because the first
    #: step pays a multi-minute compilation cost that is only repaid on long
    #: runs.
    compile_model: bool = False
    gradient_checkpointing: bool = True
    #: Supply an explicit padding mask to the attention. This is **off by
    #: default**: with right padding and causal attention the mask is
    #: mathematically unnecessary, and supplying one forces PyTorch off the
    #: FlashAttention kernel, which measured 70x slower (238 tok/s against
    #: 16,909 tok/s on the 132M configuration).
    use_padding_mask: bool = False
    validation_interval: int = 500
    checkpoint_interval: int = 500
    #: Number of intermediate ``checkpoint_step_*`` files to keep on disk.
    #: Older ones are superseded by a newer resumable checkpoint, so they
    #: are pruned to bound the disk footprint of a long run. The
    #: functionally promoted checkpoint, the loss-tracked checkpoint and the
    #: final checkpoint are never pruned.
    keep_last_checkpoints: int = 2
    #: Retained for compatibility. It is deliberately **not** used to stop
    #: training: validation loss has been measured to be an invalid
    #: selection metric for this project (in Phase-7 cycle 12 the
    #: lowest-loss checkpoint was the worst-performing one on the frozen
    #: functional suite), and a run must not be ended on that signal.
    patience: int = 2000
    min_free_disk: int = 5_000_000_000
    seed: int = 1337
    device: str = "cuda"
    vram_fraction: float = 0.85
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


def _resolve_dtype(precision: str) -> torch.dtype:
    if precision == "bf16":
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    if precision == "fp32":
        return torch.float32
    raise ValueError(f"unsupported precision: {precision}")


def _call_factory(
    factory: Callable[..., Any], epoch: int, start: int = 0
) -> Any:
    """Call a batch factory, passing the epoch index and the resume cursor.

    A factory that takes no arguments is still supported: older callers and
    the tests build their batches without caring about the epoch. A factory
    that takes two arguments is given ``(epoch, start)`` so that it can
    **skip the batches that were already consumed** without building them.
    That matters on this machine: the VM is powered off by the hypervisor
    without warning, so the run is resumed often, and collating the skipped
    batches costs about 50 ms each - eight minutes of pure overhead by the
    time a run reaches step 10,000.

    The check is on the signature rather than on a failed call, so a
    ``TypeError`` raised *inside* a factory is not swallowed.
    """

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return factory()

    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 2:
        return factory(epoch, start)
    if len(positional) == 1:
        return factory(epoch)
    return factory()


def _factory_accepts_cursor(factory: Callable[..., Any]) -> bool:
    """Whether a factory was given the resume cursor.

    A factory that takes ``(epoch, start)`` promises to yield the batches
    of the epoch **starting at ``start``**. The trainer therefore must not
    skip them a second time.
    """

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):  # pragma: no cover - builtins
        return False
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(positional) >= 2


def cosine_schedule(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """Linear warmup followed by cosine decay to ``min_ratio`` of the peak."""

    if warmup_steps and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine


class JsonlLogger:
    """Append-only JSONL event log."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a", encoding="utf-8")

    def log(self, event: str, **payload: Any) -> None:
        record = {"event": event, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        record.update(payload)
        self.handle.write(json.dumps(record, default=str) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class ModernTrainer:
    """Trains a :class:`ModernDecoderOnlyTransformer` on JSONL datasets."""

    def __init__(
        self,
        config: TrainingConfig,
        model: ModernDecoderOnlyTransformer,
        train_store,
        validation_store=None,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.train_store = train_store
        self.validation_store = validation_store
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = JsonlLogger(self.output_dir / "train_log.jsonl")

        self.device = torch.device(
            config.device if config.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.dtype = _resolve_dtype(config.precision)
        self.model.to(self.device)
        self.model.enable_checkpointing(config.gradient_checkpointing)
        if config.compile_model:
            # ``dynamic=False`` lets the compiler specialise for the fixed
            # (batch, seq) shapes that bucketed batching produces.
            self.model = torch.compile(self.model, dynamic=False)

        self.optimizer = optimizer or self._build_optimizer()
        self.global_step = 0
        self.tokens_seen = 0
        self.best_validation_loss: float | None = None
        self.steps_without_improvement = 0
        #: Position in the data stream. ``epoch`` counts passes over the
        #: corpus and ``batch_cursor`` counts the batches already consumed
        #: inside the current epoch. Both are restored on resume so that a
        #: restarted run continues in the stream instead of replaying the
        #: data that was already trained on.
        self.epoch = 0
        self.batch_cursor = 0
        self._random = random.Random(config.seed)
        torch.manual_seed(config.seed)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """Build the optimiser, preferring a fused CUDA implementation."""

        decay, no_decay = [], []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim < 2 or name.endswith(".bias"):
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        groups = [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        kind = (self.config.optimizer or "adamw").lower()
        if kind == "adafactor":
            # An absolute learning rate with relative_step disabled keeps the
            # external cosine schedule in charge; the default Adafactor
            # behaviour would silently replace it with its own.
            return torch.optim.Adafactor(
                groups,
                lr=self.config.learning_rate,
                beta2_decay=-0.8,
                eps=(None, 1e-3),
                d=1.0,
            )
        if kind != "adamw":
            raise ValueError(f"unknown optimizer {self.config.optimizer!r}")
        kwargs: dict[str, Any] = dict(
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            eps=self.config.eps,
        )
        if self.device.type == "cuda":
            kwargs["fused"] = True
        return torch.optim.AdamW(groups, **kwargs)

    # ------------------------------------------------------------------
    # schedule / checkpoint helpers
    # ------------------------------------------------------------------

    def _learning_rate(self, step: int) -> float:
        ratio = cosine_schedule(
            step, self.config.total_steps, self.config.warmup_steps, self.config.min_learning_rate_ratio
        )
        return self.config.learning_rate * ratio

    def _apply_learning_rate(self, step: int) -> float:
        lr = self._learning_rate(step)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def _check_disk(self) -> None:
        free = shutil.disk_usage(self.output_dir).free
        if free < self.config.min_free_disk:
            raise RuntimeError(f"insufficient disk space: {free} bytes free")

    def _metadata(self, validation_loss: float | None) -> ModernCheckpointMetadata:
        return ModernCheckpointMetadata.build(
            config=self.model.config,
            training_step=self.global_step,
            tokens_seen=self.tokens_seen,
            validation_loss=validation_loss,
            extra={
                "run_id": self.config.run_id,
                "precision": self.config.precision,
                "learning_rate": self._learning_rate(self.global_step),
                "gradient_accumulation_steps": self.config.gradient_accumulation_steps,
                # Where in the data stream this checkpoint was taken. A
                # resume replays the batches that were already consumed
                # unless the cursor is restored, so the cursor is part of
                # the resumable state.
                "epoch": self.epoch,
                "batch_cursor": self.batch_cursor,
                # CPU and CUDA RNG states, so a resumed run draws the same
                # dropout and sampling stream instead of silently
                # re-randomising on every restart.
                "rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                ),
            },
        )

    def save_checkpoint(
        self,
        name: str,
        validation_loss: float | None = None,
        include_optimizer: bool = True,
    ) -> Path:
        path = self.output_dir / name
        save_modern_checkpoint(
            path,
            self.model,
            self._metadata(validation_loss),
            optimizer=self.optimizer if include_optimizer else None,
            weight_dtype=torch.bfloat16,
        )
        self.logger.log(
            "checkpoint",
            path=str(path),
            step=self.global_step,
            tokens_seen=self.tokens_seen,
            validation_loss=validation_loss,
            includes_optimizer=include_optimizer,
            sha256=checkpoint_digest(path),
        )
        return path

    def _prune_step_checkpoints(self) -> None:
        """Manage the intermediate checkpoints on disk.

        A checkpoint is two files: the bf16 weights and the optimiser
        state beside it. Only the **newest** one needs the optimiser state
        - it is the resume point - so the older ones are demoted to
        weights-only. That keeps several evaluation candidates on disk
        while paying for the optimiser state once.

        Groups older than ``keep_last_checkpoints`` are removed entirely.
        Nothing else in the run directory is touched: the functionally
        promoted checkpoint, the loss-tracked checkpoint and the final
        checkpoint are never pruned, and the newest intermediate
        checkpoint always keeps its optimiser state so the run stays
        resumable.
        """

        keep = max(1, self.config.keep_last_checkpoints)
        weights = [
            path
            for path in self.output_dir.glob("checkpoint_step_*.pt")
            if not path.stem.endswith("_optimizer")
        ]

        def step_of(path: Path) -> int:
            digits = "".join(character for character in path.stem if character.isdigit())
            return int(digits) if digits else 0

        weights.sort(key=step_of)

        def drop(path: Path) -> None:
            try:
                path.unlink()
                self.logger.log("pruned_checkpoint", path=str(path), step=self.global_step)
            except FileNotFoundError:
                pass
            except OSError:  # pragma: no cover - pruning must never stop a run
                pass

        for path in weights[:-keep]:
            drop(path)
            drop(path.with_name(path.stem + "_optimizer.pt"))

        # The kept checkpoints other than the newest two are evaluation
        # candidates; their optimiser state is what does not fit. **Two**
        # checkpoints keep their optimiser state, not one: if the newest one
        # is torn by a reboot in the middle of a write, the one before it is
        # still a complete resume point. Losing the Adam moments would be
        # survivable; losing every checkpoint would not.
        for path in weights[-keep:-2]:
            drop(path.with_name(path.stem + "_optimizer.pt"))

    def load_checkpoint(self, path: str | Path) -> None:
        metadata = load_modern_checkpoint(path, self.model, optimizer=self.optimizer, map_location=str(self.device))
        self.global_step = metadata.training_step
        self.tokens_seen = metadata.tokens_seen
        if metadata.validation_loss is not None:
            self.best_validation_loss = metadata.validation_loss
        optimizer_path = Path(path).with_name(Path(path).stem + "_optimizer.pt")
        extra = metadata.extra or {}
        self.epoch = int(extra.get("epoch", 0))
        self.batch_cursor = int(extra.get("batch_cursor", 0))
        # ``torch.load(map_location=<cuda>)`` moves these byte tensors onto the
        # GPU, but set_rng_state only accepts a CPU ByteTensor. Without the
        # copy below every resume dies here with "RNG state must be a
        # torch.ByteTensor" before a single step runs.
        rng_state = extra.get("rng_state")
        if rng_state is not None:
            torch.set_rng_state(rng_state.detach().to("cpu", torch.uint8))
        cuda_rng_state = extra.get("cuda_rng_state")
        if cuda_rng_state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [state.detach().to("cpu", torch.uint8) for state in cuda_rng_state]
            )
        # Loading a 2 GB state dict leaves the caching allocator holding large
        # blocks. Without this the allocator reserves past the card limit on
        # the next steps (measured 13,064 MB reserved on a 12,227 MB GPU) and
        # every step degrades to a crawl.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.logger.log(
            "resumed",
            path=str(path),
            step=self.global_step,
            tokens_seen=self.tokens_seen,
            validation_loss=metadata.validation_loss,
            optimizer_restored=optimizer_path.exists(),
            epoch=self.epoch,
            batch_cursor=self.batch_cursor,
            note=(
                None
                if optimizer_path.exists()
                else "optimizer state missing; the Adam moments start from zero"
            ),
        )

    # ------------------------------------------------------------------
    # training
    # ------------------------------------------------------------------

    def _autocast(self):
        if self.dtype == torch.float32:
            return torch.autocast(device_type=self.device.type, enabled=False)
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def _forward_loss(self, input_ids, targets, attention_mask) -> torch.Tensor:
        with self._autocast():
            output = self.model(
                input_ids,
                targets=targets,
                attention_mask=attention_mask if self.config.use_padding_mask else None,
            )
        assert output.loss is not None
        return output.loss

    def train_step(self, batch) -> dict[str, Any]:
        """Run one optimiser step over ``gradient_accumulation_steps`` batches."""

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        token_count = 0
        grad_norm = 0.0
        lr = self._apply_learning_rate(self.global_step)
        started = time.perf_counter()

        for micro_index, (input_ids, targets, attention_mask) in enumerate(batch):
            loss = self._forward_loss(input_ids, targets, attention_mask)
            (loss / self.config.gradient_accumulation_steps).backward()
            total_loss += float(loss.detach())
            token_count += int(attention_mask.sum())
            if (micro_index + 1) % self.config.gradient_accumulation_steps == 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.config.max_grad_norm
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                lr = self._apply_learning_rate(self.global_step)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        self.tokens_seen += token_count
        return {
            "loss": total_loss / max(1, len(batch)),
            "tokens": token_count,
            "seconds": elapsed,
            "tokens_per_second": token_count / elapsed if elapsed > 0 else 0.0,
            "step": self.global_step,
            "learning_rate": lr,
            "grad_norm": float(grad_norm),
        }

    @torch.no_grad()
    def validate(self, batches, max_batches: int | None = None) -> float:
        """Average the loss over the validation split.

        ``batches`` is an iterable of micro-batch lists, the same shape
        the training loop consumes. A callable is accepted too, so a
        caller can hand over a factory and get a fresh pass over the
        split each time.
        """

        source = batches() if callable(batches) else batches
        self.model.eval()
        total_loss = 0.0
        count = 0
        for micro_batches in source:
            for input_ids, targets, attention_mask in micro_batches:
                loss = self._forward_loss(input_ids, targets, attention_mask)
                total_loss += float(loss.detach())
                count += 1
            if max_batches is not None and count >= max_batches:
                break
        self.model.train()
        return total_loss / max(1, count)

    def train(
        self,
        train_batches: Iterable | Callable[[int], Iterable],
        validation_batches: Iterable | Callable[[int], Iterable] | None = None,
        on_step: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run the training loop until ``total_steps`` or the data runs out.

        ``train_batches`` may be an iterable of micro-batch lists or a
        **factory** that returns one. A factory is what a multi-epoch run
        needs: a plain generator is exhausted after one pass, and a
        training loop that keeps asking it for batches would spin forever
        on an empty epoch.

        The factory is called with the epoch index, so each epoch can use a
        different data order. When the run is resumed, the batches that were
        already consumed in the current epoch are skipped, so a restart does
        not replay the data that has already been trained on.
        """

        self._check_disk()
        started = time.perf_counter()
        self.logger.log(
            "start",
            run_id=self.config.run_id,
            parameters=self.model.parameter_count(),
            precision=self.config.precision,
            gradient_checkpointing=self.config.gradient_checkpointing,
            train_records=len(self.train_store),
            validation_records=len(self.validation_store) if self.validation_store else 0,
            device=str(self.device),
            epoch=self.epoch,
            batch_cursor=self.batch_cursor,
        )

        stop = False
        while not stop:
            # The number of batches already consumed in this epoch, captured
            # **before** the loop starts. It must not be read from
            # ``self.batch_cursor`` inside the loop: the cursor grows as the
            # epoch is consumed, and comparing against the live value makes
            # the trainer skip every other batch.
            #
            # The cursor is also handed to the factory, so a factory that
            # takes ``(epoch, start)`` can skip the consumed batches
            # *without building them*. The trainer still skips them itself,
            # so a factory that only takes the epoch keeps working.
            resume_cursor = self.batch_cursor
            cursor_aware = callable(train_batches) and _factory_accepts_cursor(train_batches)
            epoch = (
                _call_factory(train_batches, self.epoch, resume_cursor)
                if callable(train_batches)
                else train_batches
            )
            produced = False
            skipped = 0
            for batch in epoch:
                if not cursor_aware and skipped < resume_cursor:
                    # Already trained on before the run was interrupted. A
                    # factory that was given the cursor has already dropped
                    # these batches, so this branch is only reached by a
                    # factory that ignores it.
                    skipped += 1
                    continue
                produced = True
                stats = self.train_step(batch)
                self.batch_cursor += 1
                step = stats["step"]
                self.logger.log(
                    "step",
                    step=step,
                    train_loss=round(stats["loss"], 6),
                    learning_rate=stats["learning_rate"],
                    tokens_seen=self.tokens_seen,
                    tokens_per_second=round(stats["tokens_per_second"], 1),
                    grad_norm=stats["grad_norm"],
                    vram_allocated_mb=(
                        round(torch.cuda.memory_allocated(self.device) / 1024**2, 1)
                        if self.device.type == "cuda"
                        else 0
                    ),
                    vram_reserved_mb=(
                        round(torch.cuda.memory_reserved(self.device) / 1024**2, 1)
                        if self.device.type == "cuda"
                        else 0
                    ),
                )
                if on_step is not None:
                    on_step(stats)

                if step % self.config.validation_interval == 0 and validation_batches is not None:
                    validation_loss = self.validate(
                        _call_factory(validation_batches, self.epoch)
                        if callable(validation_batches)
                        else validation_batches
                    )
                    self.logger.log(
                        "validation",
                        step=step,
                        validation_loss=round(validation_loss, 6),
                        best_validation_loss=self.best_validation_loss,
                        tokens_seen=self.tokens_seen,
                    )
                    # Validation loss is tracked but never used to stop a run
                    # or to promote a checkpoint: it has been measured to
                    # disagree with the frozen functional suite. The
                    # artefact is named for what it is.
                    if self.best_validation_loss is None or validation_loss < self.best_validation_loss:
                        self.best_validation_loss = validation_loss
                        self.steps_without_improvement = 0
                        # Weights only: this checkpoint is a candidate for
                        # evaluation, not a resume point, and the optimiser
                        # state is the larger part of a checkpoint.
                        self.save_checkpoint(
                            "checkpoint_best_validation.pt", validation_loss, include_optimizer=False
                        )
                    else:
                        self.steps_without_improvement += self.config.validation_interval

                if step % self.config.checkpoint_interval == 0:
                    self.save_checkpoint(f"checkpoint_step_{step:07d}.pt", self.best_validation_loss)
                    self._prune_step_checkpoints()

                if step >= self.config.total_steps:
                    stop = True
                if stop:
                    break

            if not produced and not stop:
                # The data source is exhausted and there is nothing left to
                # train on. Stop rather than spin on empty epochs.
                self.logger.log("data_exhausted", step=self.global_step)
                stop = True
            elif not stop:
                # The epoch is finished: move on to the next one. The batch
                # cursor resets because the new epoch starts at its first
                # batch, and the epoch index changes the data order.
                self.epoch += 1
                self.batch_cursor = 0
                self.logger.log("epoch_complete", epoch=self.epoch, step=self.global_step)
        elapsed = time.perf_counter() - started
        # Weights only: the final artefact is for evaluation, and the
        # resume point is the newest step checkpoint, which keeps its
        # optimiser state. Dropping it here saves the optimiser file.
        self.save_checkpoint("checkpoint_final.pt", self.best_validation_loss, include_optimizer=False)
        summary = {
            "run_id": self.config.run_id,
            "steps": self.global_step,
            "tokens_seen": self.tokens_seen,
            "best_validation_loss": self.best_validation_loss,
            "elapsed_seconds": round(elapsed, 2),
            "parameters": self.model.parameter_count(),
            "epoch": self.epoch,
            "batch_cursor": self.batch_cursor,
        }
        self.logger.log("complete", **summary)
        self.logger.close()
        return summary
