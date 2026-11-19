from __future__ import annotations

import json
from pathlib import Path

from src.tokenizer import NyxoTokenizer, TokenizerConfig, evaluate_records, evaluate_texts, train_from_texts

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tokenizer_samples.jsonl"


def make_tokenizer() -> NyxoTokenizer:
    records = [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    config = TokenizerConfig(
        algorithm="byte_level_bpe",
        vocab_size=512,
        min_frequency=1,
        version="evaluation-test",
    )
    return NyxoTokenizer.from_backend(
        train_from_texts([record["text"] for record in records], config),
        config,
    )


def test_text_metrics_report_correctness_and_efficiency() -> None:
    tokenizer = make_tokenizer()
    result = evaluate_texts(tokenizer, ["Mujhe code chahiye.", "def f():\n    return 1\n"])
    assert result["sample_count"] == 2
    assert result["round_trip_accuracy"] == 1.0
    assert result["unknown_token_rate"] == 0.0
    assert result["total_tokens"] > 0
    assert result["maximum_sequence_length"] >= result["average_sequence_length"]
    assert result["encoding_seconds"] >= 0
    assert result["decoding_seconds"] >= 0


def test_category_metrics_are_present() -> None:
    tokenizer = make_tokenizer()
    records = [
        {"category": "english", "text": "Build a safe API."},
        {"category": "hindi", "text": "एक API बनाइए।"},
        {"category": "code", "text": "return value + 1"},
    ]
    result = evaluate_records(tokenizer, records)
    assert set(result["by_category"]) == {"code", "english", "hindi"}
    assert all(item["round_trip_accuracy"] == 1.0 for item in result["by_category"].values())
