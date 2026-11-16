"""SwiGLU feed-forward network.

A gated MLP interleaves two parallel projections and multiplies their
non-linear and linear branches:

``y = W_down( silu(W_gate(x)) * W_up(x) )``

Compared with a plain GELU MLP of the same hidden width this uses three
matrices instead of two, so the hidden width is scaled by 2/3 to keep the
parameter count comparable (see
:func:`src.model.modern.config.swiglu_hidden_dim`).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SwiGLUFeedForward(nn.Module):
    """Gated feed-forward sublayer."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        use_bias: bool = False,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(embedding_dim, hidden_dim, bias=use_bias)
        self.up_proj = nn.Linear(embedding_dim, hidden_dim, bias=use_bias)
        self.down_proj = nn.Linear(hidden_dim, embedding_dim, bias=use_bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.dropout(self.down_proj(gated))
