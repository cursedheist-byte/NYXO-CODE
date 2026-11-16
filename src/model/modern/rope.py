"""Rotary position embeddings (RoPE).

RoPE encodes position by rotating the query and key vectors inside each
attention head, so the attention logit between two positions depends only on
their relative offset. Compared with learned absolute position embeddings
this means:

* the context length is no longer bounded by a parameter tensor, so the same
  checkpoint can be evaluated at a longer context than it was trained on;
* there are no per-position parameters, which removes a meaningful fraction
  of the embedding cost at small vocabulary sizes.

The implementation uses the "rotate half" (NeoX) convention: the head
dimension is split into two halves and the rotation is applied between them.
Angles are precomputed once for the maximum sequence length and cached as
non-persistent buffers so they travel with the checkpoint without being
serialised.
"""

from __future__ import annotations

import torch
from torch import nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the two halves of the last dimension."""

    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the rotary embedding to query and key tensors.

    ``q`` and ``k`` have shape ``[batch, heads, seq, head_dim]``; ``cos`` and
    ``sin`` have shape ``[seq, head_dim // 2]`` and are broadcast over the
    batch and head dimensions.
    """

    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_out = q * cos + _rotate_half(q) * sin
    k_out = k * cos + _rotate_half(k) * sin
    return q_out, k_out


class RotaryEmbedding(nn.Module):
    """Precomputed rotary position embedding tables."""

    def __init__(self, head_dim: int, max_sequence_length: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even for rotary embeddings")
        self.head_dim = head_dim
        self.max_sequence_length = max_sequence_length
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        positions = torch.arange(max_sequence_length, dtype=torch.float32)
        angles = torch.outer(positions, inv_freq)
        emb = torch.cat((angles, angles), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_sequence_length:
            raise ValueError(
                f"sequence length {seq_len} exceeds the configured maximum "
                f"{self.max_sequence_length}"
            )
        cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
        sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        return cos, sin
