"""Vocabulary inspection utilities."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .tokenizer import NyxoTokenizer


def vocabulary_summary(tokenizer: NyxoTokenizer) -> dict[str, Any]:
    """Return deterministic, JSON-friendly vocabulary statistics."""

    vocab = tokenizer.backend.get_vocab()
    lengths = [len(token) for token in vocab]
    first_chars = Counter(token[:1] for token in vocab if token)
    return {
        "vocab_size": tokenizer.vocab_size,
        "special_token_ids": {
            token: tokenizer.token_id(token) for token in tokenizer.config.special_tokens
        },
        "min_token_string_length": min(lengths) if lengths else 0,
        "max_token_string_length": max(lengths) if lengths else 0,
        "average_token_string_length": sum(lengths) / len(lengths) if lengths else 0.0,
        "distinct_first_characters": len(first_chars),
    }
