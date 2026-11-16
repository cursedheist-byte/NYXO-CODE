"""Tokenizer construction and CPU training interfaces."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .config import TokenizerConfig


def build_backend(config: TokenizerConfig) -> tuple[Tokenizer, object]:
    """Build a Hugging Face Tokenizers backend and its matching trainer."""

    if config.algorithm in {"byte_level_bpe", "byte_level_bpe_fallback"}:
        byte_fallback = config.algorithm == "byte_level_bpe_fallback"
        backend = Tokenizer(
            models.BPE(unk_token=config.unk_token, byte_fallback=byte_fallback)
        )
        backend.normalizer = None
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(
            add_prefix_space=config.add_prefix_space,
            use_regex=True,
        )
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            special_tokens=list(config.special_tokens),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        return backend, trainer

    if config.algorithm == "unigram_metaspace":
        backend = Tokenizer(models.Unigram())
        backend.normalizer = None
        backend.pre_tokenizer = pre_tokenizers.Metaspace(
            replacement="▁",
            prepend_scheme="always",
        )
        backend.decoder = decoders.Metaspace(
            replacement="▁",
            prepend_scheme="always",
        )
        trainer = trainers.UnigramTrainer(
            vocab_size=config.vocab_size,
            special_tokens=list(config.special_tokens),
            unk_token=config.unk_token,
        )
        return backend, trainer

    raise AssertionError(f"Unhandled tokenizer algorithm: {config.algorithm}")


def train_from_texts(
    texts: Iterable[str],
    config: TokenizerConfig,
) -> Tokenizer:
    """Train a backend from an explicit, finite sequence of text samples."""

    materialized = list(texts)
    if not materialized:
        raise ValueError("Tokenizer training requires at least one text sample")
    if any(not isinstance(text, str) for text in materialized):
        raise TypeError("Tokenizer training samples must be strings")

    backend, trainer = build_backend(config)
    backend.train_from_iterator(materialized, trainer=trainer, length=len(materialized))
    return backend


def train_from_files(
    files: Sequence[str | Path],
    config: TokenizerConfig,
) -> Tokenizer:
    """Train a backend from UTF-8 text files, one or more samples per line."""

    paths = [Path(path) for path in files]
    if not paths:
        raise ValueError("Tokenizer training requires at least one input file")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Tokenizer corpus file(s) not found: {missing}")

    backend, trainer = build_backend(config)
    backend.train([str(path) for path in paths], trainer=trainer)
    return backend
