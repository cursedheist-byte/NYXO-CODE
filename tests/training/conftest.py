from __future__ import annotations

from pathlib import Path

import pytest

from src.model import ModelConfig
from src.tokenizer import NyxoTokenizer
from src.training.data import (
    DatasetManifest,
    DeduplicationConfig,
    PreprocessingConfig,
    SplitConfig,
    deduplicate_samples,
    iter_prepared_samples,
    preprocess_jsonl,
    split_samples,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def phase4_tokenizer() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")


@pytest.fixture(scope="session")
def phase4_manifest() -> DatasetManifest:
    return DatasetManifest.load(ROOT / "configs/data/phase4_synthetic_manifest.json")


@pytest.fixture
def prepared_phase4_data(tmp_path, phase4_manifest):
    source = ROOT / "tests/fixtures/phase4_synthetic_samples.jsonl"
    processed = tmp_path / "processed.jsonl"
    report = preprocess_jsonl(
        source,
        processed,
        phase4_manifest,
        PreprocessingConfig(version=phase4_manifest.preprocessing_version),
        project_root=ROOT,
    )
    samples = tuple(iter_prepared_samples(processed))
    deduplication = deduplicate_samples(samples, DeduplicationConfig())
    split = split_samples(
        samples,
        manifest_id=phase4_manifest.manifest_id,
        dataset_version=phase4_manifest.dataset_version,
        config=SplitConfig(train_ratio=0.75, validation_ratio=0.125, test_ratio=0.125, seed=1337),
        deduplication=deduplication,
    )
    return processed, report, samples, deduplication, split


@pytest.fixture
def tiny_phase4_model_config(phase4_tokenizer) -> ModelConfig:
    return ModelConfig(
        num_layers=1,
        num_heads=2,
        embedding_dim=16,
        feed_forward_dim=32,
        max_sequence_length=64,
        dropout=0.1,
        device="cpu",
        seed=19,
    ).resolve(phase4_tokenizer.vocab_size, phase4_tokenizer.special_token_id("<pad>"))
