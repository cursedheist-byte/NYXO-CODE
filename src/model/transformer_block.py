"""Pre-normalization decoder block."""

from __future__ import annotations

import torch
from torch import nn

from .attention import CausalSelfAttention
from .feed_forward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feed_forward_dim: int,
        dropout: float,
        bias: bool = True,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dim, eps=norm_eps)
        self.attention = CausalSelfAttention(embedding_dim, num_heads, dropout, bias)
        self.feed_forward_norm = nn.LayerNorm(embedding_dim, eps=norm_eps)
        self.feed_forward = FeedForward(embedding_dim, feed_forward_dim, dropout, bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attention_norm(hidden_states), attention_mask=attention_mask
        )
        hidden_states = hidden_states + self.feed_forward(self.feed_forward_norm(hidden_states))
        return hidden_states
