from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.tokenizer import NyxoTokenizer, TokenizerConfig, train_from_files, train_from_texts

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/fixtures/tokenizer_samples.jsonl"


def fixture_records() -> list[dict[str, str]]:
    return [
        json.loads(line)
        for line in FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def fixture_texts() -> list[str]:
    return [record["text"] for record in fixture_records()]


def make_tokenizer() -> NyxoTokenizer:
    config = TokenizerConfig(
        algorithm="byte_level_bpe",
        vocab_size=512,
        min_frequency=1,
        version="test",
    )
    return NyxoTokenizer.from_backend(train_from_texts(fixture_texts(), config), config)


def test_special_token_ids_are_stable() -> None:
    tokenizer = make_tokenizer()
    assert [tokenizer.token_id(token) for token in tokenizer.config.special_tokens] == list(range(11))


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Mujhe Python में एक API बनानी है.",
        "tabs:\tvalue\nspaces:    value\n",
        "def f(x: int) -> int:\n    return x + 1\n",
        "rare Unicode: 𐍈 漢 🧑🏽\u200d💻 z\u0338",
    ],
)
def test_byte_level_round_trip_preserves_input(text: str) -> None:
    tokenizer = make_tokenizer()
    ids = tokenizer.encode(text)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_special_token_wrapping_is_explicit() -> None:
    tokenizer = make_tokenizer()
    text = "Is error ko fix karo."
    ids = tokenizer.encode(text, add_special_tokens=True)
    assert ids[0] == tokenizer.special_token_id("<bos>")
    assert ids[-1] == tokenizer.special_token_id("<eos>")
    assert tokenizer.decode(ids) == text


def test_byte_level_has_no_unknown_for_unseen_unicode() -> None:
    tokenizer = make_tokenizer()
    ids = tokenizer.encode("unseen: 𐍈 Ж 漢 ⟡")
    assert tokenizer.token_id("<unk>") not in ids
    assert tokenizer.decode(ids, skip_special_tokens=False) == "unseen: 𐍈 Ж 漢 ⟡"


def test_training_is_deterministic_for_same_inputs() -> None:
    config = TokenizerConfig(
        algorithm="byte_level_bpe",
        vocab_size=512,
        min_frequency=1,
        version="test",
    )
    first = train_from_texts(fixture_texts(), config)
    second = train_from_texts(fixture_texts(), config)
    assert first.to_str() == second.to_str()


def test_save_load_preserves_behavior(tmp_path: Path) -> None:
    base = make_tokenizer()
    tokenizer = NyxoTokenizer.from_backend(
        base.backend,
        base.config,
        metadata={"training_input": {"source_kind": "test fixture"}},
    )
    artifact_dir = tmp_path / "tokenizer"
    tokenizer.save_pretrained(artifact_dir)
    loaded = NyxoTokenizer.from_pretrained(artifact_dir)
    text = "इस function को optimize करो.\n"
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text), skip_special_tokens=False) == text
    assert loaded.metadata["training_input"]["source_kind"] == "test fixture"


def test_file_training_accepts_utf8_lines(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("Mujhe code chahiye.\nनमस्ते code.\n", encoding="utf-8")
    config = TokenizerConfig(
        algorithm="byte_level_bpe",
        vocab_size=256,
        min_frequency=1,
        version="test",
    )
    backend = train_from_files([corpus], config)
    tokenizer = NyxoTokenizer.from_backend(backend, config)
    assert tokenizer.decode(tokenizer.encode("नमस्ते code."), skip_special_tokens=False) == "नमस्ते code."


def test_invalid_normalization_is_rejected() -> None:
    with pytest.raises(ValueError, match="identity normalization"):
        TokenizerConfig(normalization="nfkc")
