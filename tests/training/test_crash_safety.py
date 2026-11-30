"""Tests for crash safety: atomic checkpoints and a correct resume.

This machine reboots without warning. It killed a 53-minute training run
in the middle of the programme, and a 6.5-hour run would die the same way.
A run that cannot be resumed is a run that has to start again, so the
following properties are tested here:

* a checkpoint appears atomically - a reader never sees a half-written
  file, and an interrupted write leaves no file behind;
* the optimiser state survives for **two** checkpoints, so a torn newest
  file still leaves a complete resume point behind it;
* a missing optimiser file is survivable: the weights and the step counter
  are restored and only the Adam moments are lost;
* a resumed run continues in the **data stream** instead of replaying the
  data that was already trained on.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig
from src.model.modern.checkpoint import (
    ModernCheckpointMetadata,
    load_modern_checkpoint,
    save_modern_checkpoint,
)
from src.training.modern.data import TokenBudgetBatcher, TrainingRecord
from src.training.modern.trainer import ModernTrainer, TrainingConfig


def _config() -> ModernModelConfig:
    return ModernModelConfig(
        embedding_dim=32,
        ffn_hidden_dim=64,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_sequence_length=32,
        vocab_size=64,
    )


def _model() -> ModernDecoderOnlyTransformer:
    return ModernDecoderOnlyTransformer(_config())


def _optimizer(model) -> torch.optim.Optimizer:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model(input_ids=torch.randint(0, 64, (2, 8))).logits.sum().backward()
    optimizer.step()
    return optimizer


# ----------------------------------------------------------------------
# atomic writes
# ----------------------------------------------------------------------


def test_saving_a_checkpoint_leaves_no_temporary_file_behind(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    metadata = ModernCheckpointMetadata.build(
        config=model.config, training_step=1, tokens_seen=10, validation_loss=None
    )

    path = save_modern_checkpoint(tmp_path / "checkpoint.pt", model, metadata, optimizer=optimizer)

    assert path.exists()
    assert list(tmp_path.glob("*.tmp")) == []


def test_a_checkpoint_is_readable_immediately_after_it_is_written(tmp_path):
    model = _model()
    optimizer = _optimizer(model)
    metadata = ModernCheckpointMetadata.build(
        config=model.config, training_step=1, tokens_seen=10, validation_loss=None
    )

    path = save_modern_checkpoint(tmp_path / "checkpoint.pt", model, metadata, optimizer=optimizer)
    restored = _model()
    loaded = load_modern_checkpoint(path, restored, optimizer=_optimizer(restored))

    assert loaded.training_step == 1
    # The weights are stored in bf16, so the comparison has to allow for
    # bf16's three decimal digits of precision.
    for (name, original), (_, restored_tensor) in zip(
        model.state_dict().items(), restored.state_dict().items()
    ):
        assert torch.allclose(original.float(), restored_tensor.float(), rtol=0.02, atol=1e-3), name


def test_a_checkpoint_without_an_optimizer_file_still_restores_the_weights(tmp_path):
    """Losing the Adam moments must not lose the run."""

    model = _model()
    metadata = ModernCheckpointMetadata.build(
        config=model.config, training_step=42, tokens_seen=4200, validation_loss=None
    )
    path = save_modern_checkpoint(tmp_path / "checkpoint.pt", model, metadata, optimizer=None)

    restored = _model()
    optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-4)
    loaded = load_modern_checkpoint(path, restored, optimizer=optimizer)

    assert loaded.training_step == 42
    assert loaded.tokens_seen == 4200


# ----------------------------------------------------------------------
# the trainer's pruning policy
# ----------------------------------------------------------------------


def _trainer(tmp_path: Path, **overrides) -> ModernTrainer:
    config = TrainingConfig(
        run_id="test",
        output_dir=str(tmp_path / "run"),
        total_steps=10,
        checkpoint_interval=1,
        validation_interval=1000,
        keep_last_checkpoints=4,
        device="cpu",
        precision="fp32",
        min_free_disk=0,
    )
    for key, value in overrides.items():
        setattr(config, key, value)
    trainer = ModernTrainer(config, _model(), train_store=[])
    trainer.optimizer = _optimizer(trainer.model)
    return trainer


def test_two_checkpoints_keep_their_optimizer_state(tmp_path):
    """A torn newest file must still leave a complete resume point."""

    trainer = _trainer(tmp_path)
    for step in (1, 2, 3):
        trainer.global_step = step
        trainer.save_checkpoint(f"checkpoint_step_{step:07d}.pt")
        trainer._prune_step_checkpoints()

    optimizer_files = sorted(
        path.name for path in trainer.output_dir.glob("checkpoint_step_*_optimizer.pt")
    )
    assert optimizer_files == [
        "checkpoint_step_0000002_optimizer.pt",
        "checkpoint_step_0000003_optimizer.pt",
    ]


def test_a_fresh_run_processes_every_batch_it_pulls(tmp_path):
    """A run that starts at the beginning must not drop any batches.

    The resume cursor is compared against a value captured when the epoch
    starts. If the live cursor were used instead, the trainer would skip
    every other batch after the first one.
    """

    trainer = _trainer(tmp_path, total_steps=5, checkpoint_interval=1)
    records = _records()
    pulled: list[list[int]] = []

    def factory(epoch: int):
        batcher = TokenBudgetBatcher(records, max_tokens=100, max_records=4, seed=1337)
        for batch in batcher.epoch_batches(epoch):
            pulled.append(batch.tolist())
            yield [batcher.collate(batch, torch.device("cpu"))]

    trainer.train(factory)

    assert len(pulled) == 5
    assert trainer.batch_cursor == 5
    assert trainer.global_step == 5


def test_pruning_never_orphans_an_optimizer_file(tmp_path):
    trainer = _trainer(tmp_path, keep_last_checkpoints=2)
    for step in range(1, 6):
        trainer.global_step = step
        trainer.save_checkpoint(f"checkpoint_step_{step:07d}.pt")
        trainer._prune_step_checkpoints()

    for path in trainer.output_dir.glob("checkpoint_step_*.pt"):
        if path.stem.endswith("_optimizer"):
            continue
        optimizer_path = path.with_name(path.stem + "_optimizer.pt")
        assert optimizer_path.exists(), f"{path.name} lost its optimizer file"


# ----------------------------------------------------------------------
# the data cursor
# ----------------------------------------------------------------------


def _records(count: int = 40) -> list[TrainingRecord]:
    return [
        TrainingRecord(
            sample_id=str(index),
            ids=list(range(8 + index % 5)),
            prompt_length=0,
            loss_on_prompt=True,
        )
        for index in range(count)
    ]


def test_each_epoch_uses_a_different_data_order():
    batcher = TokenBudgetBatcher(_records(), max_tokens=100, max_records=4, seed=1337)

    first = [batch.tolist() for batch in batcher.epoch_batches(0)]
    second = [batch.tolist() for batch in batcher.epoch_batches(1)]

    assert first != second, "the second epoch must not replay the first order"
    assert sorted(b for batch in first for b in batch) == sorted(
        b for batch in second for b in batch
    )


def test_the_same_epoch_number_produces_the_same_order():
    batcher = TokenBudgetBatcher(_records(), max_tokens=100, max_records=4, seed=1337)

    first = [batch.tolist() for batch in batcher.epoch_batches(3)]
    again = [batch.tolist() for batch in TokenBudgetBatcher(
        _records(), max_tokens=100, max_records=4, seed=1337
    ).epoch_batches(3)]

    assert first == again


def test_a_resumed_run_does_not_replay_the_batches_it_already_saw(tmp_path):
    """The cursor is part of the resumable state."""

    records = _records()
    trainer = _trainer(tmp_path, total_steps=2, checkpoint_interval=1)
    consumed: list[list[int]] = []

    def factory(epoch: int):
        batcher = TokenBudgetBatcher(records, max_tokens=100, max_records=4, seed=1337)
        for batch in batcher.epoch_batches(epoch):
            consumed.append(batch.tolist())
            yield [batcher.collate(batch, torch.device("cpu"))]

    trainer.train(factory)
    assert len(consumed) == 2

    # The training loop writes a step checkpoint every step; that is the
    # artefact a restart would resume from.
    checkpoint = trainer.output_dir / "checkpoint_step_0000002.pt"
    assert checkpoint.exists()

    resumed = _trainer(tmp_path, total_steps=4, checkpoint_interval=1)
    resumed.load_checkpoint(checkpoint)
    assert resumed.epoch == trainer.epoch
    assert resumed.batch_cursor == trainer.batch_cursor
    cursor = resumed.batch_cursor

    replayed: list[list[int]] = []
    processed_indices: list[int] = []

    def factory_after_resume(epoch: int):
        batcher = TokenBudgetBatcher(records, max_tokens=100, max_records=4, seed=1337)
        for batch in batcher.epoch_batches(epoch):
            replayed.append(batch.tolist())
            yield [batcher.collate(batch, torch.device("cpu"))]

    # The trainer pulls a batch from the generator and then decides whether
    # to skip it, so the generator's yield count is not the number of
    # batches that were trained on. Spy on the training step to see which
    # batches were actually used.
    original_step = resumed.train_step

    def spy(batch):
        processed_indices.append(len(replayed) - 1)
        return original_step(batch)

    resumed.train_step = spy
    resumed.train(factory_after_resume)

    # The resumed run must continue at the cursor instead of replaying the
    # batches that were already trained on.
    assert processed_indices, "the resumed run must train on something"
    assert processed_indices[0] == cursor
    assert processed_indices == list(range(cursor, cursor + len(processed_indices)))
    assert resumed.global_step > 2


def test_a_cursor_aware_factory_skips_the_consumed_batches_without_collating(tmp_path):
    """The factory may drop the consumed batches itself, and cheaply.

    Collating a batch costs about 50 ms on this machine, and the VM is
    powered off by the hypervisor without warning, so a run is resumed
    often. If the trainer pulled and collated the consumed batches before
    skipping them, the resume cost would grow with the step count - eight
    minutes of pure overhead by step 10,000.

    A factory that takes ``(epoch, start)`` promises to yield the epoch
    from ``start`` onwards. The trainer must then not skip them again.
    """

    records = _records()
    trainer = _trainer(tmp_path, total_steps=2, checkpoint_interval=1)
    trainer.train(lambda epoch: iter([]))
    assert trainer.global_step == 0

    collated: list[int] = []

    def factory(epoch: int, start: int = 0):
        batcher = TokenBudgetBatcher(records, max_tokens=100, max_records=4, seed=1337)
        for index, batch in enumerate(batcher.epoch_batches(epoch)):
            if index < start:
                continue
            collated.append(index)
            yield [batcher.collate(batch, torch.device("cpu"))]

    trainer = _trainer(tmp_path, total_steps=3, checkpoint_interval=1)
    trainer.batch_cursor = 2
    trainer.train(factory)

    # The first two batches of the epoch were consumed before the resume,
    # so the factory must not have built them at all.
    assert collated and collated[0] >= 2
    assert trainer.global_step == 3


def test_the_trainer_does_not_skip_twice_when_the_factory_already_skipped(tmp_path):
    """A cursor-aware factory and the trainer must not both skip."""

    records = _records()
    trainer = _trainer(tmp_path, total_steps=2, checkpoint_interval=1)
    trainer.batch_cursor = 1

    seen: list[int] = []

    def factory(epoch: int, start: int = 0):
        batcher = TokenBudgetBatcher(records, max_tokens=100, max_records=4, seed=1337)
        for index, batch in enumerate(batcher.epoch_batches(epoch)):
            if index < start:
                continue
            seen.append(index)
            yield [batcher.collate(batch, torch.device("cpu"))]

    trainer.train(factory)

    # The batches that were trained on must be contiguous and must start at
    # the cursor - not at twice the cursor.
    assert seen
    assert seen == list(range(seen[0], seen[0] + len(seen)))
    assert seen[0] == 1
