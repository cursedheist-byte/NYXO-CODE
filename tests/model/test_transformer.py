from __future__ import annotations

import torch

from src.model import DecoderOnlyTransformer


def test_forward_returns_logits_for_every_vocabulary_entry(model, model_config) -> None:
    input_ids = torch.randint(0, model_config.vocab_size, (2, 7))
    output = model(input_ids)
    assert output.logits.shape == (2, 7, model_config.vocab_size)
    assert output.loss is None
    assert torch.isfinite(output.logits).all()


def test_teacher_forcing_loss_is_finite(model, model_config) -> None:
    input_ids = torch.randint(0, model_config.vocab_size, (2, 7))
    targets = torch.randint(0, model_config.vocab_size, (2, 7))
    output = model(input_ids, targets=targets)
    assert output.loss is not None
    assert torch.isfinite(output.loss)


def test_tied_embeddings_share_storage(model) -> None:
    assert model.embeddings.token_embedding.weight.data_ptr() == model.lm_head.weight.data_ptr()


def test_parameter_count_is_positive(model) -> None:
    assert model.parameter_count() > 0
    assert model.parameter_count(trainable_only=True) == model.parameter_count()


def test_initialization_is_deterministic(model_config) -> None:
    first = DecoderOnlyTransformer(model_config)
    second = DecoderOnlyTransformer(model_config)
    assert all(
        torch.equal(first_state, second_state)
        for first_state, second_state in zip(first.state_dict().values(), second.state_dict().values())
    )
