"""Transformer feed-forward sublayer."""

from __future__ import annotations

from torch import nn


class FeedForward(nn.Module):
    def __init__(self, embedding_dim: int, feed_forward_dim: int, dropout: float, bias: bool = True) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, feed_forward_dim, bias=bias),
            nn.GELU(),
            nn.Linear(feed_forward_dim, embedding_dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, hidden_states):
        return self.network(hidden_states)
