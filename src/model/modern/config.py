"""Configuration for the modern (post-2023) decoder-only architecture.

The Phase-7 model in :mod:`src.model` is a pre-2019 baseline: LayerNorm,
learned absolute positions, GELU, a single attention head group, and a manual
attention kernel. It is frozen because existing checkpoints and the whole
evaluation harness depend on it.

This module defines the replacement architecture used from the Phase-8
training programme onwards. Everything the old model does is expressible
here, plus the components that are required to scale beyond a few hundred
million parameters:

* **RoPE** rotary position embeddings instead of learned absolute positions,
  so context length is not baked into the parameter count;
* **RMSNorm** instead of LayerNorm, which removes the mean-subtraction and
  bias terms and is cheaper per token;
* **SwiGLU** gated feed-forward instead of a plain GELU MLP;
* **GQA** grouped-query attention, so the key/value cache shrinks without
  losing head diversity;
* optional **QK-norm**, which stabilises attention logits at larger scale;
* **no bias** on the projection matrices, matching modern practice.

The configuration is intentionally explicit: every knob that changes the
parameter count or the memory profile is a named field, so a training run
can be reproduced from a single JSON file.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModernModelConfig:
    """Validated configuration for the modern decoder-only model."""

    architecture: str = "modern_decoder_only"
    num_layers: int = 24
    num_heads: int = 16
    num_kv_heads: int = 4
    embedding_dim: int = 1024
    ffn_hidden_dim: int = 2730
    max_sequence_length: int = 2048
    vocab_size: int | None = None
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    dropout: float = 0.0
    tie_embeddings: bool = True
    use_qk_norm: bool = True
    use_bias: bool = False
    attention_dropout: float = 0.0
    initializer_std: float = 0.02
    scale_embeddings: bool = True
    loss_chunk_tokens: int = 4096
    #: Recompute the chunk logits during the backward pass instead of
    #: keeping them. ``cross_entropy`` retains its float32 log-softmax
    #: output for the backward pass, so a plain chunk loop keeps one
    #: retained copy per chunk and the peak memory is unchanged by
    #: chunking. With recomputation only one chunk's logits exist at a
    #: time, which is what actually bounds the peak.
    loss_chunk_recompute: bool = True
    device: str = "auto"
    seed: int = 1337

    def __post_init__(self) -> None:
        if self.architecture != "modern_decoder_only":
            raise ValueError("Only the modern_decoder_only architecture is supported")
        if self.num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if self.num_heads < 1:
            raise ValueError("num_heads must be at least 1")
        if self.num_kv_heads < 1:
            raise ValueError("num_kv_heads must be at least 1")
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.embedding_dim < 1:
            raise ValueError("embedding_dim must be positive")
        if self.embedding_dim % self.num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.ffn_hidden_dim < 1:
            raise ValueError("ffn_hidden_dim must be positive")
        if self.max_sequence_length < 1:
            raise ValueError("max_sequence_length must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.attention_dropout < 1.0:
            raise ValueError("attention_dropout must be in [0, 1)")
        if self.rms_norm_eps <= 0.0:
            raise ValueError("rms_norm_eps must be positive")
        if self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be positive")
        if self.vocab_size is not None and self.vocab_size < 1:
            raise ValueError("vocab_size must be positive when resolved")
        if self.loss_chunk_tokens == 0:
            raise ValueError("loss_chunk_tokens must be positive (0 disables chunking)")
        if self.device != "auto" and self.device != "cpu" and not self.device.startswith("cuda"):
            raise ValueError("device must be auto, cpu, or a cuda device string")

    @property
    def head_dim(self) -> int:
        return self.embedding_dim // self.num_heads

    @property
    def kv_dim(self) -> int:
        return self.head_dim * self.num_kv_heads

    def resolve(self, vocab_size: int) -> "ModernModelConfig":
        """Bind the tokenizer vocabulary size into an immutable configuration."""

        if self.vocab_size is not None and self.vocab_size != vocab_size:
            raise ValueError(
                f"Configured vocabulary {self.vocab_size} does not match tokenizer vocabulary {vocab_size}"
            )
        return replace(self, vocab_size=vocab_size)

    def parameter_breakdown(self) -> dict[str, int]:
        """Return the exact parameter count per module.

        Computed analytically from the configuration so that a proposed
        architecture can be costed before any tensor is allocated.
        """

        if self.vocab_size is None:
            raise ValueError("vocab_size must be resolved before counting parameters")
        d = self.embedding_dim
        h = self.head_dim
        kv = self.kv_dim
        ffn = self.ffn_hidden_dim
        bias = 1 if self.use_bias else 0

        embedding = self.vocab_size * d
        # `scale_embeddings` multiplies the embedding by sqrt(d_model), a
        # fixed constant rather than a learned parameter, so it adds nothing
        # to the parameter count.

        attention = (
            d * (self.num_heads * h)          # q projection
            + bias * (self.num_heads * h)
            + d * kv                          # k projection
            + bias * kv
            + d * kv                          # v projection
            + bias * kv
            + (self.num_heads * h) * d        # output projection
            + bias * d
        )
        if self.use_qk_norm:
            # One head_dim-sized gain vector for queries and one for keys.
            attention += 2 * h

        feed_forward = d * ffn + bias * ffn + d * ffn + bias * ffn + ffn * d + bias * d

        norms = self.num_layers * 2 * d + d  # two per block plus the final norm

        total = embedding + self.num_layers * (attention + feed_forward) + norms
        if not self.tie_embeddings:
            total += self.vocab_size * d
        return {
            "embedding": embedding,
            "attention_per_layer": attention,
            "feed_forward_per_layer": feed_forward,
            "norms": norms,
            "total": total,
        }

    def parameter_count(self) -> int:
        return self.parameter_breakdown()["total"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModernModelConfig":
        return cls(**dict(values))

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "ModernModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def swiglu_hidden_dim(embedding_dim: int, multiple_of: int = 64) -> int:
    """Return the SwiGLU hidden width matching a dense GELU MLP of ``embedding_dim``.

    A gated MLP has three matrices where a dense GELU MLP has two, so the
    hidden width is scaled by 2/3 to keep the parameter count (and therefore
    the FLOP budget) comparable. Rounding up to a multiple of ``multiple_of``
    keeps the tensor shapes friendly to tensor-core kernels.
    """

    raw = int(math.ceil(8 * embedding_dim / 3))
    return int(math.ceil(raw / multiple_of) * multiple_of)
