"""Multi-head attention with grouped queries, QK-norm and a fused kernel.

The Phase-7 attention path materialises the full ``[B, H, T, T]`` score
matrix in Python. This implementation delegates the same computation to
``torch.nn.functional.scaled_dot_product_attention``, which dispatches to
the FlashAttention / memory-efficient kernels on Blackwell (sm_120). The
Flash backend never materialises the score matrix, which is what removes the
quadratic activation-memory wall and makes longer contexts affordable.

Two additional mechanisms are supported:

* **Grouped-query attention** — several query heads share one key/value
  head. This shrinks the key/value projections and the KV cache without
  reducing the number of query heads, so the model keeps its attention
  capacity while using less memory and fewer parameters.
* **QK-norm** — RMSNorm over the head dimension of the queries and keys
  before the dot product. It bounds the attention logits, which is the
  mechanism that keeps very long contexts numerically stable.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .norm import RMSNorm
from .rope import RotaryEmbedding, apply_rotary


class GroupedQueryAttention(nn.Module):
    """Causal self-attention with RoPE, optional GQA and optional QK-norm."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        num_kv_heads: int,
        max_sequence_length: int,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        use_bias: bool = False,
        use_qk_norm: bool = True,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embedding_dim // num_heads
        self.attention_dropout = attention_dropout

        self.q_proj = nn.Linear(embedding_dim, num_heads * self.head_dim, bias=use_bias)
        self.k_proj = nn.Linear(embedding_dim, num_kv_heads * self.head_dim, bias=use_bias)
        self.v_proj = nn.Linear(embedding_dim, num_kv_heads * self.head_dim, bias=use_bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, embedding_dim, bias=use_bias)

        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps) if use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps) if use_qk_norm else None

        self.rotary = RotaryEmbedding(self.head_dim, max_sequence_length, theta=rope_theta)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
        cache: dict | None = None,
    ) -> torch.Tensor:
        """Run causal self-attention.

        ``hidden_states`` has shape ``[batch, seq, embedding_dim]``.
        ``attention_mask`` is an optional additive float mask broadcastable
        to ``[batch, 1, seq, seq]``; ``None`` selects the fastest causal
        path. ``position_offset`` shifts the rotary positions, which lets a
        packed sequence continue the position counter across documents.

        ``cache`` is an optional single-entry dict used for key/value reuse.
        When it is given, ``cache["past"]`` holds the previous
        ``(keys, values)`` pair for this layer - ``None`` on the first call -
        and the resulting pair is written to ``cache["present"]``. The
        training path never passes it, so that path is unchanged.
        """

        if hidden_states.ndim != 3:
            raise ValueError("hidden_states must have shape [batch_size, sequence_length, embedding_dim]")
        batch_size, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rotary(seq_len + position_offset, hidden_states.device, q.dtype)
        if position_offset:
            cos = cos[position_offset:]
            sin = sin[position_offset:]
        q, k = apply_rotary(q, k, cos, sin)

        if self.num_kv_heads != self.num_heads:
            repeats = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeats, dim=1)
            v = v.repeat_interleave(repeats, dim=1)

        if cache is not None:
            # The key/value cache is **preallocated once** and written in
            # place. Building it with ``torch.cat`` instead allocates a new
            # block on every step - and ``cudaFree`` is a device-wide
            # synchronisation, so that path spent most of its time draining
            # the device instead of doing arithmetic. The buffer is sized
            # once, by the caller, and the slice handed to the attention is a
            # view of it.
            filled = cache.get("filled", 0)
            if cache.get("k") is None:
                capacity = cache["capacity"]
                cache["k"] = torch.zeros(
                    batch_size, self.num_heads, capacity, self.head_dim,
                    dtype=k.dtype, device=k.device,
                )
                cache["v"] = torch.zeros_like(cache["k"])
            cache["k"][:, :, filled : filled + seq_len, :] = k
            cache["v"][:, :, filled : filled + seq_len, :] = v
            filled += seq_len
            cache["filled"] = filled
            k = cache["k"][:, :, :filled]
            v = cache["v"][:, :, :filled]

        mask = attention_mask
        if mask is not None and mask.dim() == 2:
            mask = self._expand_padding_mask(mask, seq_len)
        if mask is not None:
            mask = mask.to(dtype=torch.bool)
        # With a key/value cache the query is a single token that must attend
        # to the whole cache, so the causal mask is *not* used in that case:
        # the cache holds exactly this row's own tokens, in order, and there
        # is nothing after the query to exclude.
        is_causal = mask is None and seq_len > 1
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.attention_dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=self.num_kv_heads != self.num_heads,
        )
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embedding_dim)
        return self.o_proj(out)

    @staticmethod
    def _expand_padding_mask(padding_mask: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Combine a ``[batch, seq]`` key-padding mask with the causal mask.

        This path is **not** used by the trainer. Supplying an explicit mask
        forces PyTorch off the FlashAttention kernel, which measured 70x
        slower on the Phase-8 trainer. With right padding and causal
        attention the mask is unnecessary anyway: a real token at position
        ``i`` only attends to positions ``<= i``, which are all real.
        """

        if padding_mask.dtype != torch.bool:
            padding_mask = padding_mask.bool()
        batch_size = padding_mask.shape[0]
        causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=padding_mask.device).tril()
        return causal.view(1, 1, seq_len, seq_len) & padding_mask.view(batch_size, 1, 1, seq_len)
