from __future__ import annotations

from pathlib import Path

import pytest

from src.tokenizer import NyxoTokenizer
from src.training.data import DatasetManifest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def phase4_manifest() -> DatasetManifest:
    return DatasetManifest.load(ROOT / "configs/data/phase4_synthetic_manifest.json")


@pytest.fixture(scope="session")
def phase4_tokenizer() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
