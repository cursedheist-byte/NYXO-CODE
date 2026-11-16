"""Compare tokenizer candidates on an original local JSONL fixture."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer, TokenizerConfig, evaluate_records, train_from_texts, vocabulary_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["byte_level_bpe", "byte_level_bpe_fallback", "unigram_metaspace"],
    )
    parser.add_argument("--vocab-sizes", nargs="+", type=int, default=[256, 512])
    parser.add_argument("--min-frequency", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    texts = [record["text"] for record in records]
    results = []
    for algorithm in args.algorithms:
        for vocab_size in args.vocab_sizes:
            config = TokenizerConfig(
                algorithm=algorithm,
                vocab_size=vocab_size,
                min_frequency=args.min_frequency,
                version="research-candidate",
            )
            start = time.perf_counter()
            backend = train_from_texts(texts, config)
            training_seconds = time.perf_counter() - start
            tokenizer = NyxoTokenizer.from_backend(backend, config)
            evaluation = evaluate_records(tokenizer, records)
            results.append({
                "algorithm": algorithm,
                "requested_vocab_size": vocab_size,
                "actual_vocab_size": tokenizer.vocab_size,
                "training_seconds": training_seconds,
                "serialized_backend_bytes": len(backend.to_str().encode("utf-8")),
                "vocabulary": vocabulary_summary(tokenizer),
                "evaluation": evaluation,
            })

    output = {
        "schema_version": 1,
        "fixture": str(args.input.relative_to(ROOT)) if args.input.is_relative_to(ROOT) else str(args.input),
        "sample_count": len(records),
        "synthetic_fixture_warning": "These measurements are smoke-test evidence, not production corpus quality claims.",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
