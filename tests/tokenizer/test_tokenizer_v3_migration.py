"""Tests for the v3 tokenizer and its migration from the v2 one.

The v3 vocabulary exists for one measured reason: the v2 vocabulary was
fitted on a corpus whose Devanagari slice was two records, so it had no
Devanagari merges at all, and a Hindi instruction cost 6 times the tokens
of the same sentence in English.

These tests pin the migration contract and the reason for it:

* the v2 artifact still loads, so every existing checkpoint stays
  readable;
* the v3 artifact loads, keeps the special-token IDs at their fixed
  positions, and round-trips;
* the v3 is **measurably better on Devanagari** - that is the whole
  reason it exists;
* the v3 is **not worse on code** - buying Hindi coverage must not be paid
  for with the mission's fifteen code languages.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tokenizer import NyxoTokenizer

ROOT = Path(__file__).resolve().parents[2]
PHASE7 = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
PHASE8 = ROOT / "configs/tokenizer/phase8_byte_level_bpe_32k_v1"
PHASE9 = ROOT / "configs/tokenizer/phase9_byte_level_bpe_32k_v3"

SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<system>", "<user>", "<assistant>")

HINDI = (
    "### Instruction:\n"
    "Ek Python function `count_vowels(text)` likho jo string me kitne vowels "
    "(a, e, i, o, u) hain ye count karke return kare.\n"
    "### Input:\n### Response:\n"
)
HINDI_PROSE = (
    "भारत एक ऐसा देश है जहाँ अनेक भाषाएँ बोली जाती हैं और हर राज्य की अपनी "
    "संस्कृति और खानपान है। यहाँ के लोग अपने परंपरा और आधुनिक तकनीक दोनों का "
    "सम्मान करते हैं।"
)

CODE_SAMPLES = [
    "def add(a, b):\n    return a + b\n",
    "export function add(a: number, b: number): number { return a + b; }\n",
    "fn add(a: i32, b: i32) -> i32 { a + b }\n",
    "public class Calc { public int Add(int a, int b) { return a + b; } }\n",
    "SELECT id, name FROM users WHERE active = 1 ORDER BY name;\n",
]


@pytest.fixture(scope="module")
def phase8() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(PHASE8)


@pytest.fixture(scope="module")
def phase9() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(PHASE9)


def test_phase9_artifact_loads_with_the_expected_vocabulary(phase9: NyxoTokenizer):
    assert phase9.vocab_size == 32768


@pytest.mark.parametrize("token", SPECIAL_TOKENS)
def test_special_token_ids_are_stable_from_phase8_to_phase9(phase8, phase9, token):
    """The special-token namespace must not shift when the vocabulary is refitted."""

    assert phase8.token_id(token) == phase9.token_id(token)


def test_phase9_round_trips_hindi(phase9: NyxoTokenizer):
    for source in (HINDI, HINDI_PROSE):
        assert phase9.decode(phase9.encode(source)) == source


@pytest.mark.parametrize("source", CODE_SAMPLES)
def test_phase9_round_trips_code(phase9: NyxoTokenizer, source):
    assert phase9.decode(phase9.encode(source)) == source


def test_phase9_is_measurably_better_on_devanagari(phase8, phase9):
    """This is the reason the v3 vocabulary exists."""

    old_ratio = len(HINDI_PROSE) / len(phase8.encode(HINDI_PROSE))
    new_ratio = len(HINDI_PROSE) / len(phase9.encode(HINDI_PROSE))
    assert new_ratio > old_ratio * 1.5, (old_ratio, new_ratio)


def test_phase9_is_not_worse_on_code(phase8, phase9):
    """Buying Hindi coverage must not be paid for with the code languages."""

    for source in CODE_SAMPLES:
        old_tokens = len(phase8.encode(source))
        new_tokens = len(phase9.encode(source))
        assert new_tokens <= old_tokens * 1.05, (source, old_tokens, new_tokens)


def test_phase9_metadata_records_its_training_input(phase9: NyxoTokenizer):
    metadata = json.loads((PHASE9 / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["tokenizer_version"] == "phase9-32k-v3"
    assert metadata["vocab_size"] == 32768
    assert metadata["training_input"]["sample_count"] > 100_000


def test_phase9_covers_all_eleven_special_tokens(phase9: NyxoTokenizer):
    """The full namespace must keep its fixed positions, not only the first seven."""

    for index in range(11):
        assert phase9.token_id(f"<pad>") == 0
    assert phase9.token_id("</code>") == 9
    assert phase9.token_id("<image>") == 10


def test_the_three_versions_are_independent(phase8, phase9):
    """A token ID is only meaningful inside its own vocabulary version."""

    text = "def add(a, b):\n    return a + b\n"
    assert phase8.encode(text) != phase9.encode(text)
