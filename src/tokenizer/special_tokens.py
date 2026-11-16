"""Stable special-token namespace for NYXO-CODE.

The namespace is deliberately small. Conversation and multimodal semantics are
reserved here without implementing the future product protocol.
"""

from __future__ import annotations

from collections.abc import Iterable

DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<system>",
    "<user>",
    "<assistant>",
    "<tool>",
    "<code>",
    "</code>",
    "<image>",
)


def validate_special_tokens(tokens: Iterable[str]) -> tuple[str, ...]:
    """Validate and freeze a special-token sequence."""

    normalized = tuple(tokens)
    if not normalized:
        raise ValueError("At least one special token is required")
    if any(not isinstance(token, str) or not token for token in normalized):
        raise ValueError("Special tokens must be non-empty strings")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Special tokens must be unique")
    return normalized


def special_token_ids(tokens: Iterable[str] = DEFAULT_SPECIAL_TOKENS) -> dict[str, int]:
    """Return the stable ID mapping implied by the configured ordering."""

    validated = validate_special_tokens(tokens)
    return {token: index for index, token in enumerate(validated)}
