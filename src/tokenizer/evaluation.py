"""Reproducible tokenizer quality and efficiency metrics."""

from __future__ import annotations

import re
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .tokenizer import NyxoTokenizer

WORD_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _serialized_size(path: str | Path | None) -> int | None:
    if path is None:
        return None
    root = Path(path)
    if not root.exists():
        return None
    return sum(item.stat().st_size for item in root.rglob("*") if item.is_file())


def evaluate_texts(
    tokenizer: NyxoTokenizer,
    texts: Sequence[str],
    *,
    unknown_token: str | None = None,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate correctness, fragmentation, and CPU throughput on text samples."""

    if not texts:
        raise ValueError("Evaluation requires at least one text sample")
    unknown_id = tokenizer.token_id(unknown_token or tokenizer.config.unk_token)
    total_tokens = 0
    total_chars = 0
    total_words = 0
    total_lines = 0
    total_identifiers = 0
    unknown_tokens = 0
    exact_round_trips = 0
    lengths: list[int] = []

    encoding_start = time.perf_counter()
    encoded = [tokenizer.encode(text) for text in texts]
    encoding_seconds = time.perf_counter() - encoding_start

    decoding_start = time.perf_counter()
    decoded = [tokenizer.decode(ids, skip_special_tokens=False) for ids in encoded]
    decoding_seconds = time.perf_counter() - decoding_start

    for text, ids, reconstructed in zip(texts, encoded, decoded):
        token_count = len(ids)
        total_tokens += token_count
        total_chars += len(text)
        total_words += len(WORD_PATTERN.findall(text))
        total_lines += max(1, len(text.splitlines()))
        total_identifiers += len(IDENTIFIER_PATTERN.findall(text))
        lengths.append(token_count)
        if unknown_id is not None:
            unknown_tokens += sum(token_id == unknown_id for token_id in ids)
        exact_round_trips += reconstructed == text

    serialized_size = _serialized_size(artifact_dir)
    return {
        "sample_count": len(texts),
        "round_trip_accuracy": _safe_ratio(exact_round_trips, len(texts)),
        "unknown_token_rate": _safe_ratio(unknown_tokens, total_tokens),
        "total_tokens": total_tokens,
        "average_sequence_length": _safe_ratio(total_tokens, len(texts)),
        "maximum_sequence_length": max(lengths, default=0),
        "characters_per_token": _safe_ratio(total_chars, total_tokens),
        "tokens_per_character": _safe_ratio(total_tokens, total_chars),
        "tokens_per_word": _safe_ratio(total_tokens, total_words),
        "tokens_per_line": _safe_ratio(total_tokens, total_lines),
        "tokens_per_identifier": _safe_ratio(total_tokens, total_identifiers),
        "encoding_seconds": encoding_seconds,
        "decoding_seconds": decoding_seconds,
        "encoding_samples_per_second": _safe_ratio(len(texts), encoding_seconds),
        "decoding_samples_per_second": _safe_ratio(len(texts), decoding_seconds),
        "serialized_artifact_bytes": serialized_size,
    }


def evaluate_records(
    tokenizer: NyxoTokenizer,
    records: Sequence[Mapping[str, Any]],
    *,
    text_key: str = "text",
    category_key: str = "category",
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a fixture while preserving category-specific measurements."""

    texts = [record[text_key] for record in records]
    if any(not isinstance(text, str) for text in texts):
        raise TypeError(f"All records must contain string values for {text_key!r}")
    result: dict[str, Any] = {
        "overall": evaluate_texts(tokenizer, texts, artifact_dir=artifact_dir),
        "by_category": {},
    }
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        category = str(record.get(category_key, "uncategorized"))
        grouped[category].append(record[text_key])
    for category in sorted(grouped):
        result["by_category"][category] = evaluate_texts(tokenizer, grouped[category])
    return result
