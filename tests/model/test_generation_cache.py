"""Tests for the key/value-cached generation path.

The cached decoder has to compute the same function as the uncached one -
greedy decoding with a repetition penalty over the tokens produced so far -
while doing a fraction of the work. These tests pin the equivalence on a
small model, and pin the two places where the equivalence is easy to lose:
the rotary positions of the decoded tokens, and the token set the repetition
penalty is applied over.
"""

from __future__ import annotations

import pytest
import torch

from src.model.modern import (
    ModernDecoderOnlyTransformer,
    ModernModelConfig,
    generate_batch,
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


def _model(**overrides) -> ModernDecoderOnlyTransformer:
    torch.manual_seed(11)
    return ModernDecoderOnlyTransformer(_config(**overrides))


class _StubTokenizer:
    """A deterministic tokenizer that is only used for the text output."""

    def decode(self, ids) -> str:
        return " ".join(str(int(i)) for i in ids)


def test_cached_and_uncached_generation_agree():
    model = _model()
    model.eval()
    prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10, 11, 12, 13, 14]]

    uncached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=12, repetition_penalty=1.1,
        bos_token_id=0, eos_token_id=3, device=torch.device("cpu"), use_cache=False,
    )
    cached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=12, repetition_penalty=1.1,
        bos_token_id=0, eos_token_id=3, device=torch.device("cpu"), use_cache=True,
    )

    assert cached.token_ids == uncached.token_ids
    assert cached.texts == uncached.texts
    assert cached.finish_reasons == uncached.finish_reasons


def test_cached_generation_agrees_on_a_longer_completion():
    model = _model()
    model.eval()
    prompts = [[5, 6, 7], [8, 9, 10, 11]]

    uncached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=40, repetition_penalty=1.0,
        bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=False,
    )
    cached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=40, repetition_penalty=1.0,
        bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=True,
    )

    assert cached.token_ids == uncached.token_ids


def test_cached_generation_agrees_under_a_strong_penalty():
    """A strong penalty must not separate the two paths.

    This is where the padding token in the penalty set matters: the uncached
    generator pads its batch, so the padding token is penalised for every
    shorter row, and the cached path has to reproduce that exactly.
    """
    model = _model()
    model.eval()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10]]

    uncached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=25, repetition_penalty=2.0,
        bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=False,
    )
    cached = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=25, repetition_penalty=2.0,
        bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=True,
    )

    assert cached.token_ids == uncached.token_ids


def test_penalty_mask_includes_the_padding_token_for_padded_rows():
    """The uncached generator pads to the longest prompt, so the padding token
    is part of every shorter row's penalty set - and of a finished row's set
    too, because its window keeps growing after it stopped."""
    from src.model.modern.generation import PAD_TOKEN_ID, _penalty_mask

    sequences = [[1, 2, 3], [4, 5, 6, 7]]
    finished = [False, False]
    mask = _penalty_mask(
        sequences, [0, 1], global_max_prompt=4, finished=finished,
        vocab_size=16, device=torch.device("cpu"),
    )
    # Row 0 is shorter than the longest prompt, so it is padded.
    assert bool(mask[0, PAD_TOKEN_ID])
    # Row 1 is the longest, so it is not padded; the spare slot repeats one
    # of its own tokens, which leaves the penalised set unchanged.
    assert not bool(mask[1, PAD_TOKEN_ID])
    assert set(torch.nonzero(mask[1]).flatten().tolist()) == set(sequences[1])

    # A finished row is padded even when it is the longest one.
    mask_finished = _penalty_mask(
        sequences, [1], global_max_prompt=4, finished=[False, True],
        vocab_size=16, device=torch.device("cpu"),
    )
    assert bool(mask_finished[0, PAD_TOKEN_ID])


def test_penalty_mask_is_a_boolean_vocabulary_mask():
    """The penalty set is a boolean mask over the vocabulary, not a token list.

    Rebuilding a token-id list on every decode step meant copying a
    hundred-odd ids to the device per step; the mask is updated in place.
    """
    from src.model.modern.generation import _penalty_mask

    sequences = [[1, 2, 3]]
    mask = _penalty_mask(
        sequences, [0], global_max_prompt=3, finished=[False],
        vocab_size=16, device=torch.device("cpu"),
    )
    assert mask.dtype == torch.bool
    assert mask.shape == (1, 16)
    assert set(torch.nonzero(mask[0]).flatten().tolist()) == {1, 2, 3}


def test_cache_buffer_is_written_in_place_and_never_reallocated():
    """The cache buffer is allocated once and reused.

    Building it with ``torch.cat`` allocated a fresh block every step, and
    ``cudaFree`` is a device-wide synchronisation - which is what made the
    cached path slower than the uncached one.
    """
    model = _model()
    model.eval()
    past = [
        {"capacity": 8, "filled": 0, "k": None, "v": None} for _ in model.blocks
    ]
    with torch.no_grad():
        model(torch.tensor([[1, 2, 3, 4]]), past_key_values=past)
    first = [entry["k"] for entry in past]
    first_ids = [id(entry["k"]) for entry in past]
    assert all(entry is not None for entry in first)
    assert all(entry["filled"] == 4 for entry in past)

    with torch.no_grad():
        model(torch.tensor([[5]]), position_offset=4, past_key_values=past)
    # The same tensor objects are reused, and the counter grew by one.
    assert all(id(entry["k"]) == first_ids[i] for i, entry in enumerate(past))
    assert all(entry["filled"] == 5 for entry in past)


def test_cached_generation_handles_rows_of_equal_length_together():
    """Rows of equal prompt length are batched, and must not affect each other."""
    model = _model()
    model.eval()
    prompts = [[1, 2, 3], [4, 5, 6]]

    together = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=10, repetition_penalty=1.1,
        bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=True,
    )
    alone = [
        generate_batch(
            model, [prompt], _StubTokenizer(), max_new_tokens=10, repetition_penalty=1.1,
            bos_token_id=0, eos_token_id=None, device=torch.device("cpu"), use_cache=True,
        ).token_ids[0]
        for prompt in prompts
    ]

    assert together.token_ids == alone


def test_cached_path_does_not_change_the_training_forward():
    """The cache is an inference-only addition: the training forward is unchanged."""
    model = _model()
    model.eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        plain = model(ids).logits
        past: list = [
            {"capacity": 8, "filled": 0, "k": None, "v": None}
            for _ in model.blocks
        ]
        cached = model(ids, past_key_values=past).logits
    assert torch.allclose(plain, cached, atol=1e-6)
    assert all(entry["k"] is not None for entry in past)
    assert all(entry["filled"] == 4 for entry in past)


def test_cached_generation_stops_at_the_end_of_sequence_token():
    model = _model()
    model.eval()
    prompts = [[1, 2, 3]]
    output = generate_batch(
        model, prompts, _StubTokenizer(), max_new_tokens=20, repetition_penalty=1.0,
        bos_token_id=0, eos_token_id=3, device=torch.device("cpu"), use_cache=True,
    )
    assert output.finish_reasons[0] in {"eos", "length"}
    if output.finish_reasons[0] == "eos":
        assert 3 not in output.token_ids[0]
