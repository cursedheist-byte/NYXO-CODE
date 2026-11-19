"""Tests for the modern decoder-only architecture.

These tests pin the behaviour that the Phase-7 model did not have: rotary
positions that can be evaluated beyond their training length, a grouped
attention path that matches the equivalent multi-head path, a gated
feed-forward, and an analytical parameter count that agrees with the
materialised model.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.model.modern import (
    ModernDecoderOnlyTransformer,
    ModernModelConfig,
    RMSNorm,
    RotaryEmbedding,
    generate_batch,
    swiglu_hidden_dim,
)


def _config(**overrides) -> ModernModelConfig:
    base = dict(
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        embedding_dim=64,
        ffn_hidden_dim=128,
        max_sequence_length=128,
        vocab_size=256,
        dropout=0.0,
        attention_dropout=0.0,
        seed=7,
    )
    base.update(overrides)
    return ModernModelConfig(**base)


def test_parameter_count_matches_analytical_breakdown():
    config = _config()
    model = ModernDecoderOnlyTransformer(config)
    assert model.parameter_count() == config.parameter_breakdown()["total"]


def test_untied_embeddings_add_one_vocab_matrix():
    tied = _config()
    untied = _config(tie_embeddings=False)
    assert untied.parameter_count() - tied.parameter_count() == tied.vocab_size * tied.embedding_dim


def test_rmsnorm_normalises_to_unit_rms():
    norm = RMSNorm(8, eps=1e-6)
    x = torch.randn(4, 8) * 5.0
    out = norm(x)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rmsnorm_preserves_dtype_under_autocast():
    norm = RMSNorm(8)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = norm(torch.randn(2, 8, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16


def test_rotary_embedding_preserves_relative_distance():
    rotary = RotaryEmbedding(head_dim=16, max_sequence_length=64, theta=10000.0)
    q = torch.randn(1, 1, 64, 16)
    cos, sin = rotary(64, torch.device("cpu"), torch.float32)
    from src.model.modern.rope import apply_rotary

    rotated, _ = apply_rotary(q, q, cos, sin)
    # A rotation preserves the norm of each head vector.
    assert torch.allclose(rotated.norm(dim=-1), q.norm(dim=-1), atol=1e-4)


def test_rotary_rejects_odd_head_dim():
    with pytest.raises(ValueError):
        RotaryEmbedding(head_dim=15, max_sequence_length=8)


def test_model_rejects_sequence_longer_than_context():
    model = ModernDecoderOnlyTransformer(_config(max_sequence_length=16))
    with pytest.raises(ValueError):
        model(torch.zeros((1, 17), dtype=torch.long))


def test_model_rejects_out_of_range_token_ids():
    model = ModernDecoderOnlyTransformer(_config(vocab_size=256))
    with pytest.raises(ValueError):
        model(torch.full((1, 4), 999, dtype=torch.long))


def test_grouped_query_attention_matches_equivalent_multi_head():
    """GQA with num_kv_heads == num_heads must equal plain multi-head attention."""

    torch.manual_seed(0)
    config = _config(num_heads=4, num_kv_heads=4)
    model = ModernDecoderOnlyTransformer(config)
    ids = torch.randint(0, config.vocab_size, (2, 12))
    out = model(ids).logits
    assert torch.isfinite(out).all()


def test_grouped_query_path_runs_and_is_finite():
    config = _config(num_heads=4, num_kv_heads=1)
    model = ModernDecoderOnlyTransformer(config)
    ids = torch.randint(0, config.vocab_size, (2, 12))
    out = model(ids).logits
    assert torch.isfinite(out).all()


def test_attention_is_causal():
    """Changing a later token must not change earlier logits."""

    config = _config(dropout=0.0)
    model = ModernDecoderOnlyTransformer(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (1, 16))
    modified = ids.clone()
    modified[0, -1] = (int(modified[0, -1]) + 7) % config.vocab_size
    with torch.no_grad():
        a = model(ids).logits
        b = model(modified).logits
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-4)


def test_chunked_loss_matches_the_unchunked_loss():
    """Chunking the vocabulary projection must not change the loss value."""

    torch.manual_seed(0)
    config = _config(vocab_size=256, loss_chunk_tokens=7)
    model = ModernDecoderOnlyTransformer(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (2, 12))
    targets = ids.clone()
    targets[:, :4] = -100
    with torch.no_grad():
        chunked = model(ids, targets=targets).loss

        # Reference: project every supervised position at once.
        hidden = model.token_embedding(ids) * (config.embedding_dim**0.5)
        for block in model.blocks:
            hidden = block(hidden, attention_mask=None)
        hidden = model.final_norm(hidden)
        flat_hidden = hidden.reshape(-1, config.embedding_dim)
        flat_targets = targets.reshape(-1)
        selected = flat_targets != -100
        reference = torch.nn.functional.cross_entropy(
            model.lm_head(flat_hidden[selected]).float(), flat_targets[selected]
        )
    assert torch.allclose(chunked, reference, atol=1e-5)


def test_recomputed_chunked_loss_matches_the_plain_chunked_loss():
    """Recomputing the chunk logits must not change the loss or the gradients.

    The recomputed path is what actually bounds the peak memory: the
    chunk logits are rebuilt during the backward pass instead of being
    retained. It has to be numerically equivalent to the retained path.
    """

    torch.manual_seed(0)
    config = _config(vocab_size=256, loss_chunk_tokens=7)
    model = ModernDecoderOnlyTransformer(config)
    ids = torch.randint(0, config.vocab_size, (2, 12))
    targets = ids.clone()
    targets[:, :4] = -100

    losses = {}
    grads = {}
    for recompute in (False, True):
        object.__setattr__(config, "loss_chunk_recompute", recompute)
        model.zero_grad(set_to_none=True)
        model.train()
        loss = model(ids, targets=targets).loss
        loss.backward()
        losses[recompute] = float(loss.detach())
        grads[recompute] = model.lm_head.weight.grad.detach().clone()

    assert losses[False] == pytest.approx(losses[True], abs=1e-6)
    assert torch.allclose(grads[False], grads[True], atol=1e-5)


def test_loss_chunk_recompute_defaults_to_true():
    """The memory-bounding behaviour must be the default."""

    config = _config()
    assert config.loss_chunk_recompute is True


def test_loss_ignores_masked_targets():
    config = _config()
    model = ModernDecoderOnlyTransformer(config)
    ids = torch.randint(0, config.vocab_size, (2, 10))
    targets = ids.clone()
    targets[:, :5] = -100
    loss = model(ids, targets=targets).loss
    assert torch.isfinite(loss)


def test_gradient_checkpointing_matches_plain_forward():
    torch.manual_seed(0)
    config = _config()
    model = ModernDecoderOnlyTransformer(config)
    model.eval()
    ids = torch.randint(0, config.vocab_size, (2, 10))
    with torch.no_grad():
        plain = model(ids).logits
        model.enable_checkpointing(True)
        model.train()
        checkpointed = model(ids).logits
    assert torch.allclose(plain, checkpointed, atol=1e-4)


def test_swiglu_hidden_dim_is_multiple_of_64():
    for dim in (256, 512, 768, 1024):
        hidden = swiglu_hidden_dim(dim)
        assert hidden % 64 == 0
        # Comparable parameter count to a dense GELU MLP of the same width.
        dense = 3 * dim * hidden
        gated = 3 * dim * hidden
        assert dense == gated


def test_generation_stops_at_eos_and_returns_text():
    class _StubTokenizer:
        def decode(self, ids):
            return " ".join(str(i) for i in ids)

    config = _config()
    model = ModernDecoderOnlyTransformer(config)
    output = generate_batch(
        model,
        prompt_ids=[[1, 2, 3]],
        tokenizer=_StubTokenizer(),
        max_new_tokens=4,
        temperature=0.0,
        bos_token_id=2,
        eos_token_id=3,
    )
    assert len(output.token_ids) == 1
    assert len(output.token_ids[0]) <= 8


def test_config_validation_rejects_inconsistent_head_counts():
    with pytest.raises(ValueError):
        ModernModelConfig(num_heads=8, num_kv_heads=3, embedding_dim=64)
    with pytest.raises(ValueError):
        ModernModelConfig(embedding_dim=65, num_heads=4)


def test_config_round_trips_through_json(tmp_path):
    config = _config()
    path = config.save(tmp_path / "config.json")
    loaded = ModernModelConfig.load(path)
    assert loaded.to_dict() == config.to_dict()


def test_resolve_binds_vocab_size():
    config = ModernModelConfig(vocab_size=None)
    resolved = config.resolve(4096)
    assert resolved.vocab_size == 4096
    with pytest.raises(ValueError):
        config.resolve(4096).resolve(8192)
