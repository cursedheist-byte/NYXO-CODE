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
        cache: dict | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attention(
            self.attn_norm(hidden_states), attention_mask=attention_mask, position_offset=position_offset,
            cache=cache,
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
        past_key_values: list | None = None,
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

        for index, block in enumerate(self.blocks):
            layer_cache = None
            if past_key_values is not None:
                # The cache dict is filled in place by the attention, so the
                # list does not have to be rebuilt between steps.
                layer_cache = past_key_values[index]
            if self.use_checkpoint and self.training:
                hidden_states = checkpoint(
                    block,
                    hidden_states,
                    attention_mask,
                    position_offset,
                    None,
                    use_reentrant=False,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_offset=position_offset,
                    cache=layer_cache,
                )

        hidden_states = self.final_norm(hidden_states)

        if targets is None:
            return CausalLMOutput(logits=self.lm_head(hidden_states))

        loss = self._chunked_loss(hidden_states, targets)
        return CausalLMOutput(logits=None, loss=loss)

    def _chunked_loss(self, hidden_states: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the cross-entropy without materialising the full logits.

        With a 32k vocabulary the logits tensor for a batch of 32 x 1024
        tokens is 2.1 GB in bf16, and the float32 copy that ``cross_entropy``
        wants is another 4.3 GB. That single tensor dominated the memory
        profile of the trainer.

        Three things fix it at once:

        * only the positions that are actually supervised are projected, so
          the masked-out prompt of an instruction record costs nothing;
        * the projection is applied in chunks, so the peak temporary is
          bounded by the chunk size rather than the batch size;
        * the chunk logits are **recomputed** during the backward pass.
          This last one is the part that actually reduces the peak:
          ``cross_entropy`` retains its float32 log-softmax output for the
          backward pass, so a plain chunk loop keeps one retained copy per
          chunk and the peak memory is the same as without chunking.
          Recomputation keeps only the hidden states alive and rebuilds one
          chunk of logits at a time during the backward pass.
        """

        chunk = self.config.loss_chunk_tokens
        flat_hidden = hidden_states.reshape(-1, self.config.embedding_dim)
        flat_targets = targets.reshape(-1)

        supervised = flat_targets != -100
        selected_hidden = flat_hidden[supervised]
        selected_targets = flat_targets[supervised]
        if selected_targets.numel() == 0:
            return flat_hidden.sum() * 0.0

        if chunk is None or chunk <= 0 or selected_hidden.shape[0] <= chunk:
            logits = self.lm_head(selected_hidden).float()
            return F.cross_entropy(logits, selected_targets)

        def _chunk_loss(piece_hidden: torch.Tensor, piece_targets: torch.Tensor) -> torch.Tensor:
            piece_logits = self.lm_head(piece_hidden).float()
            return F.cross_entropy(piece_logits, piece_targets, reduction="sum")

        total = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
        count = 0
        for start in range(0, selected_hidden.shape[0], chunk):
            piece_hidden = selected_hidden[start : start + chunk]
            piece_targets = selected_targets[start : start + chunk]
            if self.config.loss_chunk_recompute and self.training:
                piece_loss = checkpoint(
                    _chunk_loss, piece_hidden, piece_targets, use_reentrant=False
                )
            else:
                piece_loss = _chunk_loss(piece_hidden, piece_targets)
            total = total + piece_loss
            count += int(piece_targets.numel())
        return total / max(1, count)
