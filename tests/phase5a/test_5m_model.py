from __future__ import annotations

import torch

from src.model import DecoderOnlyTransformer


def test_5m_parameter_count_and_breakdown(phase5a_model, phase5a_config) -> None:
    assert phase5a_model.parameter_count() == 4_935_680
    assert phase5a_model.parameter_count(trainable_only=True) == 4_935_680
    assert phase5a_config.num_layers == 6
    assert phase5a_config.embedding_dim == 256
    assert phase5a_config.feed_forward_dim == 1024
    assert phase5a_model.lm_head.weight.data_ptr() == phase5a_model.embeddings.token_embedding.weight.data_ptr()


def test_5m_forward_backward_has_expected_shapes_and_finite_gradients(
    phase5a_model, phase5a_config
) -> None:
    input_ids = torch.randint(0, phase5a_config.vocab_size, (2, 12), dtype=torch.long)
    output = phase5a_model(input_ids, targets=input_ids)
    assert output.logits.shape == (2, 12, phase5a_config.vocab_size)
    assert output.loss is not None
    output.loss.backward()
    gradients = [parameter.grad for parameter in phase5a_model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_5m_initialization_is_repeatable_and_independent_from_reference(
    phase5a_config, phase5a_tokenizer
) -> None:
    first = DecoderOnlyTransformer(phase5a_config)
    second = DecoderOnlyTransformer(phase5a_config)
    assert all(
        torch.equal(first_value, second_value)
        for first_value, second_value in zip(first.state_dict().values(), second.state_dict().values())
    )
    reference_config = phase5a_config.__class__(
        num_layers=2,
        num_heads=4,
        embedding_dim=128,
        feed_forward_dim=512,
        max_sequence_length=256,
        dropout=0.1,
        seed=1337,
        device="cpu",
    ).resolve(phase5a_tokenizer.vocab_size, phase5a_tokenizer.special_token_id("<pad>"))
    reference = DecoderOnlyTransformer(reference_config)
    assert first.parameter_count() != reference.parameter_count()
    assert first.embeddings.token_embedding.weight.shape != reference.embeddings.token_embedding.weight.shape or not torch.equal(
        first.embeddings.token_embedding.weight[: reference.embeddings.token_embedding.weight.shape[0], : reference.embeddings.token_embedding.weight.shape[1]],
        reference.embeddings.token_embedding.weight,
    )


def test_5m_cuda_execution_when_available(phase5a_model, phase5a_config) -> None:
    if not torch.cuda.is_available():
        return
    device = torch.device("cuda")
    model = phase5a_model.to(device)
    input_ids = torch.randint(0, phase5a_config.vocab_size, (1, 8), device=device)
    output = model(input_ids, targets=input_ids)
    assert output.loss is not None
    output.loss.backward()
    torch.cuda.synchronize(device)
    assert torch.isfinite(output.logits).all()
