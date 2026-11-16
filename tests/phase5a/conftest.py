from __future__ import annotations

from pathlib import Path

import pytest

from src.model import DecoderOnlyTransformer, ModelConfig
from src.tokenizer import NyxoTokenizer

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def phase5a_tokenizer() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")


@pytest.fixture(scope="session")
def phase5a_config(phase5a_tokenizer) -> ModelConfig:
    return ModelConfig.load(ROOT / "configs/model/phase5a_5m.json").resolve(
        phase5a_tokenizer.vocab_size,
        phase5a_tokenizer.special_token_id("<pad>"),
    )


@pytest.fixture
def phase5a_model(phase5a_config) -> DecoderOnlyTransformer:
    return DecoderOnlyTransformer(phase5a_config)
