"""Understandable manual multi-head causal self-attention."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with an explicit causal mask."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        dropout: float,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.qkv = nn.Linear(embedding_dim, 3 * embedding_dim, bias=bias)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim, bias=bias)
        self.attention_dropout = dropout
        self.output_dropout = nn.Dropout(dropout)

    @staticmethod
    def causal_mask(sequence_length: int, device: torch.device) -> torch.Tensor:
        """Return True where attention must be blocked."""

        return torch.triu(
            torch.ones((sequence_length, sequence_length), dtype=torch.bool, device=device),
            diagonal=1,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch_size, sequence_length, embedding_dim]")
        batch_size, sequence_length, embedding_dim = hidden_states.shape
        if embedding_dim != self.embedding_dim:
            raise ValueError("hidden_states embedding dimension does not match attention configuration")
        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError("attention_mask must have shape [batch_size, sequence_length]")
            attention_mask = attention_mask.to(dtype=torch.bool)

        qkv = self.qkv(hidden_states)
        qkv = qkv.view(batch_size, sequence_length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        queries, keys, values = qkv.unbind(0)

        scores = torch.matmul(queries, keys.transpose(-2, -1)) / math.sqrt(self.head_dim)
        blocked = self.causal_mask(sequence_length, hidden_states.device)
        scores = scores.masked_fill(blocked.unsqueeze(0).unsqueeze(0), torch.finfo(scores.dtype).min)
        if attention_mask is not None:
            key_blocked = ~attention_mask[:, None, None, :]
            scores = scores.masked_fill(key_blocked, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = F.dropout(weights, p=self.attention_dropout, training=self.training)
        attended = torch.matmul(weights, values)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, sequence_length, embedding_dim)
        return self.output_dropout(self.output_projection(attended))
