"""Compare the active 512-token artifact with larger BPE vocabularies.

Trains byte-level BPE candidates on the license-approved research corpus,
evaluates them on a deterministic holdout, and reports compression, round-trip
fidelity, script coverage, identifier fertility, and context utilization.
No production tokenizer or model checkpoint is modified.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer, TokenizerConfig, train_from_texts  # noqa: E402
from src.tokenizer.evaluation import IDENTIFIER_PATTERN, evaluate_texts  # noqa: E402

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
HINGLISH_WORDS = (
    " hai ",
    " nahi ",
    " kya ",
    " aap ",
    " bhai ",
    " karna ",
    " hota ",
    " kar ",
    " raha ",
    " mujhe ",
    " tum ",
    " yeh ",
    " voh ",
    " bhi ",
    " sab ",
    " kaise ",
)


def _script_of(text: str) -> str:
    if DEVANAGARI.search(text):
        return "devanagari"
    lowered = f" {text.lower()} "
    if sum(lowered.count(word) for word in HINGLISH_WORDS) >= 2:
        return "hinglish"
    return "latin"


def _load(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_extra(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for record in _load(path):
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        records.append(
            {
                "text": text,
                "script": record.get("script") or _script_of(text),
                "language": str(record.get("language", "unknown")),
                "category": str(record.get("category", "uncategorized")),
            }
        )
    return records


def _evaluate_extra(tokenizer: NyxoTokenizer, records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"overall": {}, "by_category": {}, "by_script": {}}
    by_category: dict[str, list[str]] = defaultdict(list)
    by_script: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record["text"])
        by_script[record["script"]].append(record["text"])
    return {
        "overall": evaluate_texts(tokenizer, [record["text"] for record in records]),
        "by_category": {
            category: evaluate_texts(tokenizer, texts) for category, texts in sorted(by_category.items())
        },
        "by_script": {
            script: evaluate_texts(tokenizer, texts) for script, texts in sorted(by_script.items())
        },
    }


def _length_stats(lengths: list[int]) -> dict[str, Any]:
    if not lengths:
        return {}
    ordered = sorted(lengths)
    return {
        "count": len(ordered),
        "mean": statistics.fmean(ordered),
        "p50": ordered[len(ordered) // 2],
        "p90": ordered[int(len(ordered) * 0.9)],
        "p95": ordered[int(len(ordered) * 0.95)],
        "p99": ordered[int(len(ordered) * 0.99)],
        "max": ordered[-1],
        "fraction_within_256": sum(1 for value in ordered if value <= 256) / len(ordered),
        "fraction_within_1024": sum(1 for value in ordered if value <= 1024) / len(ordered),
    }


def _identifier_fertility(tokenizer: NyxoTokenizer, texts: list[str]) -> dict[str, float]:
    identifiers = 0
    tokens = 0
    for text in texts:
        for identifier in IDENTIFIER_PATTERN.findall(text):
            identifiers += 1
            tokens += len(tokenizer.encode(identifier))
    return {
        "identifiers": identifiers,
        "tokens": tokens,
        "tokens_per_identifier": tokens / identifiers if identifiers else 0.0,
    }


def _evaluate(tokenizer: NyxoTokenizer, records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for record in records:
        grouped[record.get("script", "latin")].append(record["text"])
    texts = [record["text"] for record in records]
    lengths = [len(tokenizer.encode(text)) for text in texts]
    overall = evaluate_texts(tokenizer, texts)
    overall["sequence_lengths"] = _length_stats(lengths)
    overall["identifier_fertility"] = _identifier_fertility(tokenizer, texts)
    overall["by_script"] = {
        script: {
            **evaluate_texts(tokenizer, subset),
            "sequence_lengths": _length_stats([len(tokenizer.encode(text)) for text in subset]),
        }
        for script, subset in sorted(grouped.items())
        if subset
    }
    overall["by_language"] = {}
    languages: dict[str, list[str]] = defaultdict(list)
    for record in records:
        languages[str(record.get("language", "unknown"))].append(record["text"])
    for language, subset in sorted(languages.items()):
        if len(subset) < 50:
            continue
        metrics = evaluate_texts(tokenizer, subset)
        overall["by_language"][language] = {
            key: metrics[key]
            for key in ("sample_count", "characters_per_token", "unknown_token_rate", "round_trip_accuracy")
        }
    return overall


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "studio" / "workspace" / "tokenizer_research")
    parser.add_argument(
        "--baseline-artifact",
        type=Path,
        default=ROOT / "configs" / "tokenizer" / "phase2_byte_level_bpe_v0_1",
    )
    parser.add_argument("--vocab-sizes", type=int, nargs="+", default=[8192, 16384, 24576, 32768])
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--eval-limit", type=int, default=6000)
    parser.add_argument(
        "--extra-eval",
        type=Path,
        default=ROOT / "tests" / "fixtures" / "tokenizer_samples.jsonl",
        help="Supplementary English/Hinglish/Devanagari instruction fixture.",
    )
    args = parser.parse_args()

    train_records = _load(args.corpus / "corpus_train.jsonl")
    eval_records = _load(args.corpus / "corpus_eval.jsonl")
    extra_records = _load_extra(args.extra_eval) if args.extra_eval.is_file() else []
    if len(eval_records) > args.eval_limit:
        step = len(eval_records) / args.eval_limit
        eval_records = [eval_records[int(index * step)] for index in range(args.eval_limit)]
    train_texts = [record["text"] for record in train_records]
    print(f"train={len(train_texts)} eval={len(eval_records)}", flush=True)

    results: list[dict[str, Any]] = []
    baseline = NyxoTokenizer.from_pretrained(args.baseline_artifact)
    baseline_metrics = _evaluate(baseline, eval_records)
    results.append(
        {
            "name": "active-512",
            "requested_vocab_size": 512,
            "actual_vocab_size": baseline.vocab_size,
            "training_seconds": 0.0,
            "artifact": str(args.baseline_artifact.relative_to(ROOT)),
            "evaluation": baseline_metrics,
            "instruction_unicode_evaluation": _evaluate_extra(baseline, extra_records),
        }
    )
    print("active-512", baseline_metrics["characters_per_token"], flush=True)

    for vocab_size in args.vocab_sizes:
        config = TokenizerConfig(
            algorithm="byte_level_bpe",
            vocab_size=vocab_size,
            min_frequency=args.min_frequency,
            version="production-candidate",
        )
        started = time.perf_counter()
        backend = train_from_texts(train_texts, config)
        training_seconds = time.perf_counter() - started
        tokenizer = NyxoTokenizer.from_backend(backend, config)
        artifact = args.corpus / "candidates" / f"vocab_{vocab_size}"
        artifact.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(artifact)
        config.save(artifact / "config.json")
        metrics = _evaluate(tokenizer, eval_records)
        results.append(
            {
                "name": f"candidate-{vocab_size}",
                "requested_vocab_size": vocab_size,
                "actual_vocab_size": tokenizer.vocab_size,
                "training_seconds": training_seconds,
                "artifact": str(artifact.relative_to(ROOT)),
                "evaluation": metrics,
                "instruction_unicode_evaluation": _evaluate_extra(tokenizer, extra_records),
            }
        )
        print(
            vocab_size,
            "actual",
            tokenizer.vocab_size,
            "chars/token",
            round(metrics["characters_per_token"], 4),
            "train_s",
            round(training_seconds, 1),
            flush=True,
        )

    baseline_cpt = baseline_metrics["characters_per_token"]
    for item in results:
        item["compression_vs_active"] = (
            item["evaluation"]["characters_per_token"] / baseline_cpt if baseline_cpt else None
        )
        item["round_trip_ok"] = item["evaluation"]["round_trip_accuracy"] >= 0.999
        item["unknown_rate"] = item["evaluation"]["unknown_token_rate"]
        item["within_256"] = item["evaluation"]["sequence_lengths"]["fraction_within_256"]
        item["embedding_parameters_at_256_hidden"] = item["actual_vocab_size"] * 256

    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "corpus": str(args.corpus.relative_to(ROOT)),
        "train_samples": len(train_texts),
        "eval_samples": len(eval_records),
        "train_characters": sum(len(text) for text in train_texts),
        "algorithm": "byte_level_bpe",
        "min_frequency": args.min_frequency,
        "extra_eval": str(args.extra_eval.relative_to(ROOT)) if args.extra_eval.is_file() else None,
        "extra_eval_samples": len(extra_records),
        "results": results,
        "decision": "Evidence only. The active tokenizer and all checkpoints remain unchanged pending owner approval.",
    }
    output = args.corpus / "tokenizer_comparison.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({item["name"]: round(item["compression_vs_active"], 3) for item in results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
