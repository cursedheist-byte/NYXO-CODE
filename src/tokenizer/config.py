"""Configuration and validation for tokenizer experiments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .special_tokens import DEFAULT_SPECIAL_TOKENS, validate_special_tokens

SUPPORTED_ALGORITHMS = frozenset(
    {
        "byte_level_bpe",
        "byte_level_bpe_fallback",
        "unigram_metaspace",
    }
)


@dataclass(frozen=True)
class TokenizerConfig:
    """Versioned tokenizer construction settings.

    ``byte_level_bpe`` is the selected NYXO-CODE baseline. The other values are
    supported for controlled research comparisons and are not silently used by
    the production-facing default.
    """

    algorithm: str = "byte_level_bpe"
    vocab_size: int = 8192
    min_frequency: int = 2
    unk_token: str = "<unk>"
    special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS
    add_prefix_space: bool = False
    normalization: str = "identity"
    version: str = "0.1.0"

    def __post_init__(self) -> None:
        if self.algorithm not in SUPPORTED_ALGORITHMS:
            supported = ", ".join(sorted(SUPPORTED_ALGORITHMS))
            raise ValueError(f"Unsupported tokenizer algorithm {self.algorithm!r}; choose {supported}")
        if self.vocab_size < 16:
            raise ValueError("vocab_size must be at least 16")
        if self.min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        if not self.unk_token:
            raise ValueError("unk_token must be non-empty")
        tokens = validate_special_tokens(self.special_tokens)
        if self.unk_token not in tokens:
            raise ValueError("unk_token must be present in special_tokens")
        if self.normalization != "identity":
            raise ValueError(
                "Only identity normalization is currently supported; lossy normalization requires a documented decision"
            )
        object.__setattr__(self, "special_tokens", tokens)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable configuration mapping."""

        return {
            "algorithm": self.algorithm,
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "unk_token": self.unk_token,
            "special_tokens": list(self.special_tokens),
            "add_prefix_space": self.add_prefix_space,
            "normalization": self.normalization,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "TokenizerConfig":
        values = dict(values)
        if "special_tokens" in values:
            values["special_tokens"] = tuple(values["special_tokens"])
        return cls(**values)

    def save(self, path: str | Path) -> Path:
        """Write the configuration as stable, human-readable JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "TokenizerConfig":
        source = Path(path)
        return cls.from_dict(json.loads(source.read_text(encoding="utf-8")))
