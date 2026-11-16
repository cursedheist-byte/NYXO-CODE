"""Token and learned positional embeddings."""

from __future__ import annotations

import torch
from torch import nn


class TokenPositionEmbeddings(nn.Module):
    """Embed token IDs and add learned positions."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        max_sequence_length: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.max_sequence_length = max_sequence_length
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(max_sequence_length, embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length]")
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"sequence length {sequence_length} exceeds context {self.max_sequence_length}"
            )
        if input_ids.numel() and (
            input_ids.min().item() < 0 or input_ids.max().item() >= self.vocab_size
        ):
            raise ValueError("input_ids contains a token ID outside the tokenizer vocabulary")
        positions = torch.arange(sequence_length, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, sequence_length)
        return self.dropout(self.token_embedding(input_ids) + self.position_embedding(positions))
