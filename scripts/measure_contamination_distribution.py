"""Measure the contamination overlap distribution of a corpus.

The screening threshold is a policy decision, so it is made from
measurements rather than from a guess. This script scans a corpus once and
reports, for every candidate record, the best coverage of a protected item
(the fraction of a benchmark task the record reproduces) and the best
similarity (the Jaccard index against a benchmark task).

It then reports how many records exceed each candidate threshold, and
shows examples so the records near the cut can be inspected.

Usage::

    .venv/Scripts/python.exe scripts/measure_contamination_distribution.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data.contamination import (  # noqa: E402
    DEFAULT_THRESHOLD,
    MIN_OVERLAP,
    build_contamination_index,
    shingle_ids,
    words,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=ROOT / "studio/workspace/datasets/nyxo-code-multilang-corpus-v1",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "docs/evaluation/contamination_distribution.json")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60])
    parser.add_argument("--examples", type=int, default=40)
    args = parser.parse_args()

    index = build_contamination_index()
    print(
        f"protected items: {len(index.items)} | distinct shingles: {len(index.shingles)} | "
        f"vocabulary: {len(index.word_ids)}",
        flush=True,
    )

    over_coverage = Counter()
    over_jaccard = Counter()
    over_either = Counter()
    best_rows: list[tuple[float, float, str, str, str]] = []
    scanned = 0

    for split in ("train", "validation", "dev"):
        path = args.corpus_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text = record.get("text") or ""
                ids = [index.word_id(word) for word in words(text)]
                shingles = shingle_ids(ids)
                if not shingles:
                    scanned += 1
                    continue

                overlaps: Counter[str] = Counter()
                candidate = set(shingles)
                for shingle in candidate:
                    for label in index.shingles.get(shingle, ()):
                        overlaps[label] += 1

                best_cov = 0.0
                best_jac = 0.0
                best_label = ""
                for label, overlap in overlaps.items():
                    if overlap < MIN_OVERLAP:
                        continue
                    item = index.items[label]
                    coverage = overlap / max(1, len(item.shingles))
                    union = len(candidate) + len(item.shingles) - overlap
                    jaccard = overlap / max(1, union)
                    if coverage > best_cov:
                        best_cov = coverage
                        best_label = label
                    best_jac = max(best_jac, jaccard)

                for threshold in args.thresholds:
                    if best_cov >= threshold:
                        over_coverage[threshold] += 1
                    if best_jac >= threshold:
                        over_jaccard[threshold] += 1
                    if max(best_cov, best_jac) >= threshold:
                        over_either[threshold] += 1

                best_rows.append(
                    (
                        best_cov,
                        best_jac,
                        best_label,
                        record.get("language") or "?",
                        (record.get("provenance") or {}).get("source", "?"),
                    )
                )
                scanned += 1
                if scanned % 100_000 == 0:
                    print(f"  scanned {scanned:,}", flush=True)

    best_rows.sort(reverse=True)
    print(f"scanned {scanned:,} records")

    payload = {
        "corpus_dir": str(args.corpus_dir),
        "scanned": scanned,
        "protected_items": len(index.items),
        "protected_shingles": len(index.shingles),
        "threshold_table": {
            str(threshold): {
                "over_coverage": over_coverage[threshold],
                "over_jaccard": over_jaccard[threshold],
                "over_either": over_either[threshold],
                "share_percent": round(100.0 * over_either[threshold] / max(1, scanned), 4),
            }
            for threshold in args.thresholds
        },
        "default_threshold": DEFAULT_THRESHOLD,
        "top_records": [
            {
                "coverage": round(cov, 4),
                "jaccard": round(jac, 4),
                "label": label,
                "language": lang,
                "source": source,
            }
            for cov, jac, label, lang, source in best_rows[: args.examples]
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["threshold_table"], indent=2))
    print("worst records:")
    for row in payload["top_records"][:20]:
        print(f"  cov={row['coverage']:.3f} jac={row['jaccard']:.3f} {row['label']:<28} {row['language']:<10} {row['source']}")
    print(f"written {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
