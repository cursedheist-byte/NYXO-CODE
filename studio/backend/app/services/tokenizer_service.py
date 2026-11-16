"""Tokenizer analysis, dataset measurements, and candidate experiments."""

from __future__ import annotations

import hashlib
import math
import statistics
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from src.tokenizer import NyxoTokenizer
from src.tokenizer.config import TokenizerConfig
from src.tokenizer.trainer import train_from_texts
from src.training.data import iter_prepared_samples

from ..config import get_settings
from ..db import SessionLocal
from ..models import Approval, CandidateTokenizer, utcnow
from .dataset_service import get_dataset
from .events import log_event
from .jobs import JobContext

CANDIDATE_ALGORITHM = "byte_level_bpe"
CANDIDATE_TRAINING_SAMPLES = 8_000
CANDIDATE_MAX_SAMPLE_CHARS = 4_000
TOKENIZER_SAMPLE_CAP = 20_000


def _artifact_path(artifact: str | None) -> Path:
    settings = get_settings()
    path = settings.resolve(artifact or settings.training.default_tokenizer_artifact)
    if not path.is_dir():
        raise FileNotFoundError(f"Tokenizer artifact directory not found: {path}")
    return path


def load_tokenizer(artifact: str | None = None) -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(_artifact_path(artifact))


def _vocabulary_profile(tokenizer: NyxoTokenizer) -> dict[str, Any]:
    vocabulary = tokenizer.backend.get_vocab()
    lengths = Counter(min(len(token), 24) for token in vocabulary)
    histogram: dict[str, int] = {}
    for length, count in sorted(lengths.items()):
        key = f"{length}" if length < 24 else "24+"
        histogram[key] = histogram.get(key, 0) + count
    samples: list[str] = []
    for token in sorted(vocabulary, key=lambda item: (len(item), item)):
        if token in tokenizer.config.special_tokens:
            continue
        samples.append(token)
        if len(samples) >= 60:
            break
    return {
        "entries": len(vocabulary),
        "token_length_histogram": histogram,
        "sample_tokens": samples,
    }


def tokenizer_overview(artifact: str | None = None) -> dict[str, Any]:
    settings = get_settings()
    tokenizer = load_tokenizer(artifact)
    path = _artifact_path(artifact)
    profile = _vocabulary_profile(tokenizer)
    return {
        "active_artifact": settings.training.default_tokenizer_artifact,
        "artifact_path": str(path),
        "artifact_id": hashlib.sha256(
            (tokenizer.config.version + tokenizer.backend.to_str()).encode("utf-8")
        ).hexdigest(),
        "config": tokenizer.config.to_dict(),
        "vocab_size": tokenizer.vocab_size,
        "special_token_ids": {
            token: tokenizer.token_id(token) for token in tokenizer.config.special_tokens
        },
        "metadata": tokenizer.metadata,
        "vocabulary": profile,
        "is_active": path.resolve() == _artifact_path(None).resolve(),
    }


def preview_tokenization(text: str, artifact: str | None = None) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TypeError("Tokenizer preview input must be a string")
    if len(text) > 20_000:
        raise ValueError("Tokenizer preview input is limited to 20,000 characters")
    tokenizer = load_tokenizer(artifact)
    ids = tokenizer.encode(text, add_special_tokens=True)
    token_strings = tokenizer.token_strings(text)
    decoded = tokenizer.decode(ids, skip_special_tokens=True)
    return {
        "artifact_path": str(_artifact_path(artifact)),
        "characters": len(text),
        "tokens": len(ids),
        "content_tokens": len(token_strings),
        "chars_per_token": round(len(text) / len(ids), 3) if ids else 0.0,
        "token_ids": ids,
        "token_strings": token_strings,
        "decoded": decoded,
        "round_trip_exact": decoded == text,
        "unknown_token_id": tokenizer.token_id("<unk>"),
        "unknown_tokens": [token for token in token_strings if token == "<unk>"],
    }


def _percentile(values: list[int], ratio: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * ratio) - 1))
    return ordered[index]


def _sample_stats(samples: list[tuple[str, str]], tokenizer: NyxoTokenizer) -> dict[str, Any]:
    lengths: list[int] = []
    unknown = 0
    total_tokens = 0
    total_chars = 0
    context_counts = {str(limit): 0 for limit in (128, 256, 512, 1024, 2048, 4096)}
    for _sample_id, text in samples:
        ids = tokenizer.encode(text, add_special_tokens=True)
        length = len(ids)
        lengths.append(length)
        total_tokens += length
        total_chars += len(text)
        unknown += sum(1 for token_id in ids if token_id == tokenizer.token_id("<unk>"))
        for limit in context_counts:
            if length <= int(limit):
                context_counts[limit] += 1
    count = len(lengths)
    return {
        "samples": count,
        "tokens": total_tokens,
        "characters": total_chars,
        "vocab_size": tokenizer.vocab_size,
        "sequence_length": {
            "mean": round(total_tokens / count, 2) if count else 0.0,
            "median": statistics.median(lengths) if lengths else 0,
            "p90": _percentile(lengths, 0.90),
            "p99": _percentile(lengths, 0.99),
            "max": max(lengths) if lengths else 0,
            "min": min(lengths) if lengths else 0,
        },
        "chars_per_token": round(total_chars / total_tokens, 3) if total_tokens else 0.0,
        "unknown_tokens": unknown,
        "unknown_token_rate": round(unknown / total_tokens, 6) if total_tokens else 0.0,
        "context_distribution": {
            limit: {
                "samples": value,
                "percent": round(value / count * 100.0, 2) if count else 0.0,
            }
            for limit, value in context_counts.items()
        },
    }


def _dataset_samples(dataset_id: str, cap: int = TOKENIZER_SAMPLE_CAP) -> list[tuple[str, str]]:
    dataset = get_dataset(dataset_id)
    if not dataset.processed_path or not Path(dataset.processed_path).is_file():
        raise ValueError("Dataset has no processed records")
    samples: list[tuple[str, str]] = []
    for sample in iter_prepared_samples(dataset.processed_path):
        samples.append((sample.sample_id, sample.text))
        if len(samples) >= cap:
            break
    return samples


def dataset_token_report(dataset_id: str, artifact: str | None = None) -> dict[str, Any]:
    tokenizer = load_tokenizer(artifact)
    samples = _dataset_samples(dataset_id)
    stats = _sample_stats(samples, tokenizer)
    stats["dataset_id"] = dataset_id
    stats["artifact_path"] = str(_artifact_path(artifact))
    stats["configured_context"] = int(get_dataset(dataset_id).max_sample_tokens or 0)
    return stats


def _candidate_directory(candidate_id: str) -> Path:
    return get_settings().workspace_dir / "tokenizer_candidates" / candidate_id


def create_candidate_record(*, vocab_size: int, dataset_id: str) -> CandidateTokenizer:
    if not 512 <= vocab_size <= 65_536:
        raise ValueError("Candidate vocabulary size must be between 512 and 65,536")
    get_dataset(dataset_id)
    candidate_id = uuid.uuid4().hex
    with SessionLocal() as session:
        session.add(
            CandidateTokenizer(
                id=candidate_id,
                vocab_size=vocab_size,
                status="queued",
                statistics={"dataset_id": dataset_id},
            )
        )
        session.commit()
    log_event(
        "Tokenizer candidate queued",
        source="tokenizer",
        details={"candidate_id": candidate_id, "vocab_size": vocab_size, "dataset_id": dataset_id},
    )
    return get_candidate(candidate_id)


def get_candidate(candidate_id: str) -> CandidateTokenizer:
    with SessionLocal() as session:
        record = session.get(CandidateTokenizer, candidate_id)
        if record is None:
            raise KeyError(f"Unknown tokenizer candidate: {candidate_id}")
        session.expunge(record)
        return record


def run_candidate_training(context: JobContext, candidate_id: str) -> dict[str, Any]:
    settings = get_settings()
    candidate = get_candidate(candidate_id)
    dataset_id = str((candidate.statistics or {}).get("dataset_id", ""))
    if not dataset_id:
        raise ValueError("Candidate is missing its source dataset")
    try:
        with SessionLocal() as session:
            record = session.get(CandidateTokenizer, candidate_id)
            if record is not None:
                record.status = "training"
                session.commit()
        context.progress(5.0, "Loading dataset samples for tokenizer experiment")
        dataset = get_dataset(dataset_id)
        if not dataset.processed_path:
            raise ValueError("Dataset has no processed records")
        texts: list[str] = []
        for sample in iter_prepared_samples(dataset.processed_path):
            text = sample.text[:CANDIDATE_MAX_SAMPLE_CHARS]
            if text.strip():
                texts.append(text)
            if len(texts) >= CANDIDATE_TRAINING_SAMPLES:
                break
            if len(texts) % 500 == 0:
                context.check_cancelled()
        if not texts:
            raise ValueError("Dataset produced no text for tokenizer training")

        context.progress(25.0, f"Training {candidate.vocab_size}-vocabulary candidate")
        config = TokenizerConfig(
            algorithm=CANDIDATE_ALGORITHM,
            vocab_size=candidate.vocab_size,
            min_frequency=2,
            version=f"studio-candidate-{candidate.vocab_size}",
        )
        backend = train_from_texts(texts, config)
        context.check_cancelled()
        tokenizer = NyxoTokenizer.from_backend(
            backend,
            config,
            metadata={
                "trained_by": "NYXO Repository Training Studio",
                "dataset_id": dataset_id,
                "training_samples": len(texts),
                "algorithm": CANDIDATE_ALGORITHM,
            },
        )
        directory = _candidate_directory(candidate_id)
        tokenizer.save_pretrained(
            directory,
            metadata={"candidate_id": candidate_id, "dataset_id": dataset_id},
        )
        context.progress(70.0, "Measuring candidate against the dataset")
        evaluation = _sample_stats(
            _dataset_samples(dataset_id, cap=5_000),
            tokenizer,
        )
        baseline = _sample_stats(_dataset_samples(dataset_id, cap=5_000), load_tokenizer(None))
        evaluation.update(
            {
                "dataset_id": dataset_id,
                "training_samples": len(texts),
                "activated": False,
                "baseline": baseline,
                "tokens_vs_baseline": (
                    round(
                        (baseline["tokens"] - evaluation["tokens"]) / baseline["tokens"] * 100.0,
                        3,
                    )
                    if baseline["tokens"]
                    else None
                ),
                "note": "Candidates are experiments only; the active tokenizer is never replaced automatically.",
            }
        )
        with SessionLocal() as session:
            record = session.get(CandidateTokenizer, candidate_id)
            if record is not None:
                record.status = "ready"
                record.artifact_path = str(directory)
                record.statistics = evaluation
                record.completed_at = utcnow()
                session.commit()
        context.progress(100.0, "Tokenizer candidate ready")
        log_event(
            "Tokenizer candidate trained",
            source="tokenizer",
            details={
                "candidate_id": candidate_id,
                "vocab_size": tokenizer.vocab_size,
                "artifact_path": str(directory),
            },
        )
        return {
            "candidate_id": candidate_id,
            "artifact_path": str(directory),
            "vocab_size": tokenizer.vocab_size,
            "statistics": evaluation,
        }
    except Exception as exc:  # noqa: BLE001 - job boundary
        with SessionLocal() as session:
            record = session.get(CandidateTokenizer, candidate_id)
            if record is not None:
                record.status = "failed"
                record.error = f"{type(exc).__name__}: {exc}"[:4000]
                record.completed_at = utcnow()
                session.commit()
        raise


def approve_candidate(candidate_id: str, *, reference: str, note: str | None = None) -> CandidateTokenizer:
    if not reference.strip():
        raise ValueError("Approving a tokenizer candidate requires an owner approval reference")
    candidate = get_candidate(candidate_id)
    if candidate.status != "ready":
        raise ValueError(f"Only ready candidates can be approved (status {candidate.status})")
    with SessionLocal() as session:
        session.add(
            Approval(
                kind="tokenizer_candidate",
                subject_id=candidate_id,
                decision="approved",
                reference=reference.strip(),
                note=note,
            )
        )
        record = session.get(CandidateTokenizer, candidate_id)
        if record is not None:
            record.status = "approved"
        session.commit()
    log_event(
        "Tokenizer candidate approved for explicit use",
        source="tokenizer",
        details={"candidate_id": candidate_id, "reference": reference},
    )
    return get_candidate(candidate_id)


def list_candidates() -> list[dict[str, Any]]:
    with SessionLocal() as session:
        rows = session.query(CandidateTokenizer).order_by(CandidateTokenizer.created_at.desc()).all()
        return [
            {
                "id": row.id,
                "vocab_size": row.vocab_size,
                "status": row.status,
                "artifact_path": row.artifact_path,
                "statistics": row.statistics,
                "error": row.error,
                "created_at": row.created_at,
                "completed_at": row.completed_at,
            }
            for row in rows
        ]