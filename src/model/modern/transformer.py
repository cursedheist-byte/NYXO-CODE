"""Modern decoder-only language model.

This is the Phase-8 architecture: pre-norm blocks built from RMSNorm,
grouped-query attention with RoPE and QK-norm, and a SwiGLU feed-forward.
It is a separate class tree from :class:`src.model.transformer.DecoderOnlyTransformer`
so that every existing checkpoint, test and evaluation harness keeps working
against the frozen Phase-7 model.

Two capabilities that the old model lacks are built in from the start:

* **Gradient checkpointing** — ``use_checkpoint=True`` recomputes block
  activations during the backward pass instead of storing them, which trades
  roughly 30 % extra compute for a large reduction in activation memory.
  That trade is what makes models an order of magnitude larger trainable on
  a single consumer GPU.
* **Autocast-friendly numerics** — all reductions that can overflow run in
  float32 regardless of the surrounding autocast dtype.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import GroupedQueryAttention
from .config import ModernModelConfig
from .ffn import SwiGLUFeedForward
from .norm import RMSNorm


@dataclass
class CausalLMOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None


class ModernBlock(nn.Module):
    """Pre-norm decoder block."""

    def __init__(self, config: ModernModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.embedding_dim, eps=config.rms_norm_eps)
        self.attention = GroupedQueryAttention(
            embedding_dim=config.embedding_dim,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            max_sequence_length=config.max_sequence_length,
            rope_theta=config.rope_theta,
            dropout=config.dropout,
            attention_dropout=config.attention_dropout,
            use_bias=config.use_bias,
            use_qk_norm=config.use_qk_norm,
            rms_norm_eps=config.rms_norm_eps,
        )
        self.ffn_norm = RMSNorm(config.embedding_dim, eps=config.rms_norm_eps)
        self.feed_forward = SwiGLUFeedForward(
            embedding_dim=config.embedding_dim,
            hidden_dim=config.ffn_hidden_dim,
            dropout=config.dropout,
            use_bias=config.use_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attn_norm(hidden_states), attention_mask=attention_mask, position_offset=position_offset
        )
        hidden_states = hidden_states + self.feed_forward(self.ffn_norm(hidden_states))
        return hidden_states


class ModernDecoderOnlyTransformer(nn.Module):
    """Decoder-only transformer initialised from random weights."""

    def __init__(self, config: ModernModelConfig, use_checkpoint: bool = False) -> None:
        super().__init__()
        if config.vocab_size is None:
            raise ValueError("ModernModelConfig must be resolved with a tokenizer vocabulary size")
        self.config = config
        self.use_checkpoint = use_checkpoint

        self.token_embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([ModernBlock(config) for _ in range(config.num_layers)])
        self.final_norm = RMSNorm(config.embedding_dim, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.embedding_dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.seed)
            self._initialize_weights()

    def _initialize_weights(self) -> None:
        std = self.config.initializer_std
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)

        # Scale residual output projections by 1/sqrt(2 * num_layers) so the
        # variance of the residual stream stays constant with depth. Without
        # this the logit magnitudes grow with the layer count and the first
        # training run spends its budget fighting the activation scale.
        residual_scale = (2.0 * self.config.num_layers) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.attention.o_proj.weight, mean=0.0, std=std * residual_scale)
            nn.init.normal_(block.feed_forward.down_proj.weight, mean=0.0, std=std * residual_scale)
        if not self.config.tie_embeddings:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=std)

    @property
    def vocab_size(self) -> int:
        assert self.config.vocab_size is not None
        return self.config.vocab_size

    def parameter_count(self, trainable_only: bool = False) -> int:
        parameters = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in parameters if p.requires_grad)
        return sum(p.numel() for p in parameters)

    def enable_checkpointing(self, enabled: bool = True) -> None:
        self.use_checkpoint = enabled

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_offset: int = 0,
    ) -> CausalLMOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch_size, sequence_length]")
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_sequence_length:
            raise ValueError(
                f"sequence length {seq_len} exceeds context {self.config.max_sequence_length}"
            )
        if input_ids.numel() and (
            input_ids.min().item() < 0 or input_ids.max().item() >= self.vocab_size
        ):
            raise ValueError("input_ids contains a token ID outside the tokenizer vocabulary")

        hidden_states = self.token_embedding(input_ids)
        if self.config.scale_embeddings:
            hidden_states = hidden_states * (self.config.embedding_dim ** 0.5)
        hidden_states = self.embedding_dropout(hidden_states)

        for block in self.blocks:
            if self.use_checkpoint and self.training:
                hidden_states = checkpoint(
                    block,
                    hidden_states,
                    attention_mask,
                    position_offset,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states, attention_mask=attention_mask, position_offset=position_offset
                )

        logits = self.lm_head(self.final_norm(hidden_states))

        loss = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")
            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return CausalLMOutput(logits=logits, loss=loss)
