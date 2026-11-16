from __future__ import annotations

from pathlib import Path

import pytest

from src.model import DecoderOnlyTransformer, ModelConfig
from src.tokenizer import NyxoTokenizer

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_ARTIFACT = ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1"


@pytest.fixture(scope="session")
def tokenizer() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(TOKENIZER_ARTIFACT)


@pytest.fixture
def model_config(tokenizer: NyxoTokenizer) -> ModelConfig:
    return ModelConfig(
        num_layers=2,
        num_heads=4,
        embedding_dim=32,
        feed_forward_dim=64,
        max_sequence_length=32,
        dropout=0.0,
        device="cpu",
        seed=7,
    ).resolve(tokenizer.vocab_size, tokenizer.special_token_id("<pad>"))


@pytest.fixture
def model(model_config: ModelConfig) -> DecoderOnlyTransformer:
    return DecoderOnlyTransformer(model_config)
