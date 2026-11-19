"""Independently verify the rebuilt multi-language corpus.

The corpus builder screens for contamination with its own index, and that
index had two defects that its own report could not reveal: the overlap
was measured against the *union* of a whole family of protected tasks
rather than per task, and the denominator was the candidate instead of
the protected item. Both defects let near-duplicates of a single
benchmark task through while the builder reported a clean corpus.

This script therefore re-derives the answer from the artefacts on disk
rather than trusting the builder's counters:

1. **Composition** - record counts, language mix and source mix are read
   back from the written JSONL files, so a miscount in the builder cannot
   hide.
2. **Contamination** - every record is re-scanned against the protected
   evaluation sets (the frozen 39-task benchmark, HumanEval, the MBPP
   range the held-out suite uses, and the held-out suite itself) using the
   shared screening implementation, which measures the overlap per
   protected item and reports both the coverage of the protected item and
   the similarity of the candidate.
3. **Schema** - one record per split is validated against the documented
   record schema.

Usage::

    .venv/Scripts/python.exe scripts/verify_corpus_contamination.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data.contamination import (  # noqa: E402
    DEFAULT_THRESHOLD,
    build_contamination_index,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=ROOT / "studio/workspace/datasets/nyxo-code-multilang-corpus-v1",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evaluation/corpus_verification.json")
    args = parser.parse_args()

    index = build_contamination_index()
    print(
        f"protected items: {len(index.items)} | distinct shingles: {len(index.shingles)}",
        flush=True,
    )

    language_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    split_counts: dict[str, int] = {}
    hits: list[dict] = []
    schema_problems: list[str] = []
    required = {
        "sample_id", "task_type", "pool", "category", "level", "language",
        "origin", "split", "prompt", "response", "text", "sha256", "provenance",
    }

    for split in ("train", "validation", "dev"):
        path = args.corpus_dir / f"{split}.jsonl"
        if not path.exists():
            schema_problems.append(f"missing split file: {path.name}")
            continue
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                count += 1
                language_counts[record.get("language") or "unknown"] += 1
                source_counts[(record.get("provenance") or {}).get("source", "unknown")] += 1
                if count == 1:
                    missing = required - set(record)
                    if missing:
                        schema_problems.append(f"{split}: missing fields {sorted(missing)}")
                found = index.scan(record.get("text") or "", args.threshold)
                if found:
                    hits.append(
                        {
                            "split": split,
                            "sample_id": record.get("sample_id"),
                            "language": record.get("language"),
                            "source": (record.get("provenance") or {}).get("source"),
                            "matches": found,
                        }
                    )
        split_counts[split] = count
        print(f"  {split}: {count:,} records", flush=True)

    total = sum(split_counts.values())
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_dir": str(args.corpus_dir),
        "threshold": args.threshold,
        "measure": "max(coverage of the protected item, similarity of the candidate)",
        "protected_items": len(index.items),
        "protected_shingles": len(index.shingles),
        "split_counts": split_counts,
        "total_records": total,
        "language_counts": dict(language_counts.most_common()),
        "source_counts": dict(source_counts.most_common()),
        "python_share": round(language_counts.get("python", 0) / max(1, total), 4),
        "contamination_hits": len(hits),
        "contamination_examples": hits[:50],
        "schema_problems": schema_problems,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "contamination_examples"}, indent=2))
    print(f"written {args.output}")
    return 1 if hits or schema_problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
