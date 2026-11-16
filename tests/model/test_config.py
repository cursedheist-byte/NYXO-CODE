from __future__ import annotations

import pytest

from src.model import ModelConfig


def test_config_resolves_dynamic_vocabulary(tokenizer) -> None:
    config = ModelConfig(embedding_dim=32, num_heads=4).resolve(tokenizer.vocab_size, 0)
    assert config.vocab_size == tokenizer.vocab_size
    assert config.pad_token_id == 0


def test_config_rejects_non_divisible_attention_dimensions() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(embedding_dim=30, num_heads=4)


def test_config_rejects_invalid_dropout() -> None:
    with pytest.raises(ValueError, match="dropout"):
        ModelConfig(dropout=1.0)


def test_config_rejects_vocabulary_mismatch(tokenizer) -> None:
    with pytest.raises(ValueError, match="does not match"):
        ModelConfig(vocab_size=17, embedding_dim=32, num_heads=4).resolve(tokenizer.vocab_size)
