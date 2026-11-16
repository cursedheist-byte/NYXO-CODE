"""NYXO-CODE tokenizer subsystem.

The subsystem intentionally has no dependency on the future Transformer or
training code. It owns tokenizer configuration, training, serialization,
encoding/decoding, and evaluation helpers.
"""

from .config import SUPPORTED_ALGORITHMS, TokenizerConfig
from .evaluation import evaluate_records, evaluate_texts
from .serialization import load_artifact, save_artifact
from .special_tokens import DEFAULT_SPECIAL_TOKENS, special_token_ids
from .tokenizer import NyxoTokenizer
from .trainer import build_backend, train_from_files, train_from_texts
from .vocabulary import vocabulary_summary

__all__ = [
    "DEFAULT_SPECIAL_TOKENS",
    "NyxoTokenizer",
    "SUPPORTED_ALGORITHMS",
    "TokenizerConfig",
    "build_backend",
    "evaluate_records",
    "evaluate_texts",
    "load_artifact",
    "save_artifact",
    "special_token_ids",
    "train_from_files",
    "train_from_texts",
    "vocabulary_summary",
]
