"""Validated configuration for the tiny decoder-only reference model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Small, explicit Transformer configuration.

    ``vocab_size=None`` is intentional: the model must resolve it from the
    loaded tokenizer artifact rather than hardcoding the fixture vocabulary.
    """

    architecture: str = "decoder_only"
    num_layers: int = 2
    num_heads: int = 4
    embedding_dim: int = 128
    feed_forward_dim: int = 512
    max_sequence_length: int = 256
    dropout: float = 0.1
    bias: bool = True
    vocab_size: int | None = None
    device: str = "auto"
    seed: int = 1337
    tie_embeddings: bool = True
    norm_eps: float = 1e-5
    pad_token_id: int | None = None

    def __post_init__(self) -> None:
        if self.architecture != "decoder_only":
            raise ValueError("Only the decoder_only architecture is supported")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.feed_forward_dim < 1:
            raise ValueError("feed_forward_dim must be positive")
        if self.max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.norm_eps <= 0.0:
            raise ValueError("norm_eps must be positive")
        if self.vocab_size is not None and self.vocab_size < 1:
            raise ValueError("vocab_size must be positive when resolved")
        if self.pad_token_id is not None:
            if self.vocab_size is not None and not 0 <= self.pad_token_id < self.vocab_size:
                raise ValueError("pad_token_id must be within the resolved vocabulary")
        if self.device != "auto" and self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be auto, cpu, or a cuda device string")

    def resolve(self, vocab_size: int, pad_token_id: int | None = None) -> "ModelConfig":
        """Resolve dynamic tokenizer values into an immutable model config."""

        if self.vocab_size is not None and self.vocab_size != vocab_size:
            raise ValueError(
                f"Configured vocabulary {self.vocab_size} does not match tokenizer vocabulary {vocab_size}"
            )
        resolved_pad = self.pad_token_id if pad_token_id is None else pad_token_id
        return replace(self, vocab_size=vocab_size, pad_token_id=resolved_pad)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        return cls(**dict(values))

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
