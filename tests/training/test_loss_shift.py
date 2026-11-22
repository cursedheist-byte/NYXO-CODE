"""Regression tests for the training-signal alignment.

These tests exist because the modern trainer once trained the model to
predict the token it had just been given.

The modern stack built its targets as a copy of the input ids, so position
``t`` was asked to predict ``input_ids[t]``. With the LM head tied to the
token embedding and the embedding scaled by ``sqrt(embedding_dim)``, the
logit of the *input* token is enormous, so the copy task was already
solved at initialisation. The training loss collapsed to 1e-4 within a
couple of hundred steps and looked completely healthy while the model
learned nothing about language.

The correct convention is the standard one: position ``t`` predicts the
token at ``t + 1``.

Two things are asserted here:

* the *shape* of the target array - it must be shifted, and the prompt
  mask must follow the shift;
* the *observable consequence* - a randomly initialised model must report
  a loss of about ``ln(vocab_size)``, because it knows nothing about the
  corpus. A loss far below that is the signature of the copy task.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig
from src.training.modern.data import (
    BOS,
    EOS,
    IGNORE_INDEX,
    PAD,
    TokenBudgetBatcher,
    TrainingRecord,
    _build_targets,
)

ROOT = Path(__file__).resolve().parents[2]


def _tiny_config(vocab_size: int) -> ModernModelConfig:
    return ModernModelConfig(
        embedding_dim=32,
        ffn_hidden_dim=64,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        max_sequence_length=64,
        vocab_size=vocab_size,
        tie_embeddings=True,
        scale_embeddings=True,
    )


# ----------------------------------------------------------------------
# the shape of the target array
# ----------------------------------------------------------------------


def test_targets_are_shifted_by_one_position():
    ids = np.asarray([[10, 11, 12, 13]], dtype=np.int64)
    prompt_lengths = np.asarray([0], dtype=np.int32)
    loss_on_prompt = np.asarray([True])

    targets = _build_targets(ids, prompt_lengths, loss_on_prompt)

    # Position t predicts the token at t+1, so the target values are the
    # input tokens moved one position to the left.
    assert targets[0, 0] == 11
    assert targets[0, 1] == 12
    assert targets[0, 2] == 13
    # The last position has no successor, so it contributes nothing.
    assert targets[0, 3] == IGNORE_INDEX


def test_targets_are_not_a_copy_of_the_inputs():
    """The regression this file guards against, stated directly."""

    ids = np.asarray([[10, 11, 12, 13]], dtype=np.int64)
    prompt_lengths = np.asarray([0], dtype=np.int32)
    loss_on_prompt = np.asarray([True])

    targets = _build_targets(ids, prompt_lengths, loss_on_prompt)

    assert not np.array_equal(targets[:, :-1], ids[:, :-1])


def test_the_prompt_mask_follows_the_shift():
    """The first response token is predicted from the last prompt token."""

    ids = np.asarray([[BOS, 5, 6, EOS]], dtype=np.int64)
    prompt_lengths = np.asarray([2], dtype=np.int32)
    loss_on_prompt = np.asarray([False])

    targets = _build_targets(ids, prompt_lengths, loss_on_prompt)

    # Position 0 predicts ids[1], which is still prompt content -> ignored.
    assert targets[0, 0] == IGNORE_INDEX
    # Position 1 predicts ids[2], the first response token -> supervised.
    assert targets[0, 1] == 6
    assert targets[0, 2] == EOS


def test_a_record_without_a_prompt_supervises_every_token_but_the_last():
    ids = np.asarray([[BOS, 7, 8, EOS]], dtype=np.int64)
    prompt_lengths = np.asarray([0], dtype=np.int32)
    loss_on_prompt = np.asarray([True])

    targets = _build_targets(ids, prompt_lengths, loss_on_prompt)

    assert targets[0, 0] == 7
    assert targets[0, 1] == 8
    assert targets[0, 2] == EOS
    assert targets[0, 3] == IGNORE_INDEX


def test_collate_produces_shifted_targets():
    records = [
        TrainingRecord(sample_id="a", ids=[BOS, 5, 6, EOS], prompt_length=2, loss_on_prompt=False),
        TrainingRecord(sample_id="b", ids=[BOS, 7, 8, EOS], prompt_length=0, loss_on_prompt=True),
    ]
    batcher = TokenBudgetBatcher(records, max_tokens=100)
    input_ids, targets, attention_mask = batcher.collate(
        np.asarray([0, 1]), torch.device("cpu")
    )

    # Row 0: the prompt is ids[0:2]; ids[1] is ignored, ids[2] is the first
    # supervised target.
    assert targets[0, 0].item() == IGNORE_INDEX
    assert targets[0, 1].item() == 6
    assert targets[0, 2].item() == EOS
    assert targets[0, 3].item() == IGNORE_INDEX

    # Row 1: no prompt, so every token except the last is supervised.
    assert targets[1, 0].item() == 7
    assert targets[1, 1].item() == 8
    assert targets[1, 2].item() == EOS
    assert targets[1, 3].item() == IGNORE_INDEX


# ----------------------------------------------------------------------
# the observable consequence
# ----------------------------------------------------------------------


def test_an_initialised_model_reports_the_uniform_loss_on_next_token_targets():
    """A model that knows nothing must report about ln(vocab_size)."""

    vocab_size = 256
    torch.manual_seed(7)
    model = ModernDecoderOnlyTransformer(_tiny_config(vocab_size))
    model.eval()

    generator = torch.Generator().manual_seed(11)
    input_ids = torch.randint(0, vocab_size, (4, 32), generator=generator)

    targets = torch.full_like(input_ids, IGNORE_INDEX)
    targets[:, :-1] = input_ids[:, 1:]

    with torch.no_grad():
        loss = model(input_ids, targets=targets).loss

    uniform = math.log(vocab_size)
    assert abs(float(loss) - uniform) / uniform < 0.2, (
        f"expected roughly ln(vocab_size)={uniform:.3f}, got {float(loss):.3f}"
    )


def test_the_copy_convention_reports_a_much_lower_loss_than_the_correct_one():
    """The copy task is artificially easy - that is why the bug was silent."""

    vocab_size = 256
    torch.manual_seed(7)
    model = ModernDecoderOnlyTransformer(_tiny_config(vocab_size))
    model.eval()

    generator = torch.Generator().manual_seed(11)
    input_ids = torch.randint(0, vocab_size, (4, 32), generator=generator)

    shifted = torch.full_like(input_ids, IGNORE_INDEX)
    shifted[:, :-1] = input_ids[:, 1:]

    copied = input_ids.clone()

    with torch.no_grad():
        loss_shifted = float(model(input_ids, targets=shifted).loss)
        loss_copied = float(model(input_ids, targets=copied).loss)

    assert loss_copied < loss_shifted, (
        f"the copy convention should be easier: {loss_copied:.3f} vs {loss_shifted:.3f}"
    )


def test_a_short_training_run_does_not_collapse_the_loss_to_zero():
    """Training on a real batch must behave like language modelling."""

    vocab_size = 512
    torch.manual_seed(3)
    config = _tiny_config(vocab_size)
    model = ModernDecoderOnlyTransformer(config)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    generator = torch.Generator().manual_seed(5)
    input_ids = torch.randint(0, vocab_size, (8, 64), generator=generator)
    targets = torch.full_like(input_ids, IGNORE_INDEX)
    targets[:, :-1] = input_ids[:, 1:]

    losses = []
    for _ in range(20):
        loss = model(input_ids, targets=targets).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))

    assert losses[-1] < losses[0], "the loss should decrease"
    # A copy-trained model reaches a loss near zero within a few hundred
    # steps. Twenty steps of a real objective must not.
    assert losses[-1] > 0.5 * math.log(vocab_size), (
        f"the loss collapsed to {losses[-1]:.4f}, which is the copy-task signature"
    )


def test_padding_is_never_a_target():
    records = [
        TrainingRecord(sample_id="a", ids=[BOS, 5, 6, EOS], prompt_length=0, loss_on_prompt=True),
        TrainingRecord(sample_id="b", ids=[BOS, 7, EOS], prompt_length=0, loss_on_prompt=True),
    ]
    batcher = TokenBudgetBatcher(records, max_tokens=100)
    input_ids, targets, attention_mask = batcher.collate(
        np.asarray([0, 1]), torch.device("cpu")
    )

    # The second record is three tokens long, so the fourth column is
    # padding. The target at position 2 would be that padding token, and it
    # must be excluded from the loss.
    assert input_ids[1, 3].item() == PAD
    assert targets[1, 2].item() == IGNORE_INDEX
    assert targets[1, 3].item() == IGNORE_INDEX
    # The real tokens are supervised.
    assert targets[1, 0].item() == 7
    assert targets[1, 1].item() == EOS
