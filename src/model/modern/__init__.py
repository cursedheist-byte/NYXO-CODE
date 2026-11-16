"""Modern decoder-only architecture and training stack (Phase 8+).

The Phase-7 model in :mod:`src.model` is frozen: every existing checkpoint
and evaluation harness depends on it. This package is the replacement used
from the Phase-8 programme onwards.
"""

from .attention import GroupedQueryAttention
from .checkpoint import (
    ModernCheckpointMetadata,
    checkpoint_digest,
    load_modern_checkpoint,
    save_modern_checkpoint,
    write_run_metadata,
)
from .config import ModernModelConfig, swiglu_hidden_dim
from .ffn import SwiGLUFeedForward
from .generation import GenerationOutput, generate_batch
from .norm import RMSNorm
from .rope import RotaryEmbedding, apply_rotary
from .transformer import CausalLMOutput, ModernDecoderOnlyTransformer

__all__ = [
    "CausalLMOutput",
    "GenerationOutput",
    "GroupedQueryAttention",
    "ModernCheckpointMetadata",
    "ModernDecoderOnlyTransformer",
    "ModernModelConfig",
    "RMSNorm",
    "RotaryEmbedding",
    "SwiGLUFeedForward",
    "apply_rotary",
    "checkpoint_digest",
    "generate_batch",
    "load_modern_checkpoint",
    "save_modern_checkpoint",
    "swiglu_hidden_dim",
    "write_run_metadata",
]
