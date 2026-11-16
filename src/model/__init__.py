"""NYXO-CODE Phase 3 reference Transformer."""

from .attention import CausalSelfAttention
from .checkpoint import (
    checkpoint_metadata,
    load_checkpoint,
    save_checkpoint,
    tokenizer_artifact_id,
)
from .config import ModelConfig
from .embeddings import TokenPositionEmbeddings
from .evaluation import evaluate_model
from .feed_forward import FeedForward
from .generation import generate_ids, generate_text
from .training import TrainingConfig, build_batch, set_seed, train_model
from .transformer import CausalLMOutput, DecoderOnlyTransformer
from .transformer_block import TransformerBlock

__all__ = [
    "CausalLMOutput",
    "CausalSelfAttention",
    "DecoderOnlyTransformer",
    "FeedForward",
    "ModelConfig",
    "TokenPositionEmbeddings",
    "TrainingConfig",
    "TransformerBlock",
    "build_batch",
    "checkpoint_metadata",
    "evaluate_model",
    "generate_ids",
    "generate_text",
    "load_checkpoint",
    "save_checkpoint",
    "set_seed",
    "tokenizer_artifact_id",
    "train_model",
]
