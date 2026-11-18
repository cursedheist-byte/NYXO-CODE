"""Tests for the Phase-8 tokenizer and its migration from the Phase-7 one.

The Phase-7 project had no vocabulary-migration mechanism: changing the
vocabulary meant a new tokenizer version, a new artifact directory and a
full retrain, with every existing checkpoint invalidated. That is
documented, but it was never *tested*.

These tests pin the migration contract:

* the Phase-7 artifact still loads and still round-trips, so every existing
  checkpoint remains readable;
* the Phase-8 artifact loads, keeps the special-token IDs at their fixed
  positions, and round-trips;
* the two artifacts are independent — loading one does not mutate the
  other, and a token ID means the same thing only inside its own version;
* the Phase-8 vocabulary is measurably more efficient on multi-language
  code than the Phase-7 vocabulary.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tokenizer import NyxoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PHASE7 = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
PHASE8 = ROOT / "configs/tokenizer/phase8_byte_level_bpe_32k_v1"

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>")


@pytest.fixture(scope="module")
def phase7() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(PHASE7)


@pytest.fixture(scope="module")
def phase8() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(PHASE8)


def test_phase7_artifact_still_loads(phase7: NyxoTokenizer):
    assert phase7.vocab_size == 8192


def test_phase8_artifact_loads_with_the_expected_vocabulary(phase8: NyxoTokenizer):
    assert phase8.vocab_size == 32768


@pytest.mark.parametrize("token", SPECIAL_TOKENS)
def test_special_token_ids_are_stable_across_versions(phase7, phase8, token):
    """The special-token namespace must not shift when the vocabulary grows."""

    assert phase7.token_id(token) == phase8.token_id(token)


def test_phase7_round_trips_code(phase7: NyxoTokenizer):
    source = "def add(a, b):\n    return a + b\n"
    assert phase7.decode(phase7.encode(source)) == source


def test_phase8_round_trips_code(phase8: NyxoTokenizer):
    source = "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"
    assert phase8.decode(phase8.encode(source)) == source


def test_phase8_round_trips_multilingual_text(phase8: NyxoTokenizer):
    for source in (
        "const x = () => 42;\n",
        "public class A { void m() {} }\n",
        "SELECT id FROM users WHERE age > 30;\n",
        "<?php function f($a) { return $a; }\n",
        "function Get-Item { param($x) }\n",
    ):
        assert phase8.decode(phase8.encode(source)) == source


def test_the_two_versions_are_independent(phase7, phase8):
    """A token ID is only meaningful inside its own vocabulary version."""

    text = "def add(a, b):\n    return a + b\n"
    assert phase7.encode(text) != phase8.encode(text)


def test_phase8_metadata_records_its_training_input(phase8: NyxoTokenizer):
    metadata = json.loads((PHASE8 / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["tokenizer_version"] == "phase8-32k-v1"
    assert metadata["vocab_size"] == 32768
    assert metadata["training_input"]["sample_count"] > 50_000


def test_phase8_is_more_efficient_than_phase7_on_multilingual_code(phase7, phase8):
    """A larger vocabulary must not be fitted at the cost of compression."""

    samples = [
        "def add(a, b):\n    return a + b\n",
        "export function add(a: number, b: number): number { return a + b; }\n",
        "fn add(a: i32, b: i32) -> i32 { a + b }\n",
        "public class Calc { public int Add(int a, int b) { return a + b; } }\n",
        "SELECT id, name FROM users WHERE active = 1 ORDER BY name;\n",
    ]
    characters = sum(len(sample) for sample in samples)
    old_tokens = sum(len(phase7.encode(sample)) for sample in samples)
    new_tokens = sum(len(phase8.encode(sample)) for sample in samples)
    assert new_tokens < old_tokens
    assert characters / new_tokens > characters / old_tokens


def test_batch_encoding_matches_single_encoding(phase8: NyxoTokenizer):
    texts = ["def f(): pass", "class B: pass", "x = [1, 2, 3]"]
    batch = phase8.encode_batch(texts)
    for text, encoded in zip(texts, batch):
        assert encoded == phase8.encode(text)
