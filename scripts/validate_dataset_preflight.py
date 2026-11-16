"""Read-only preflight validation of a built dataset before any training run.

Checks split-assignment integrity, batch shapes, sequence-length bounds, and
tokenizer round-trip on the first batches of each split. Performs no optimizer
steps and writes nothing to the dataset directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402
from src.training.data.streaming import iter_token_batches  # noqa: E402

DEFAULT_DATASET = ROOT / "studio/workspace/datasets/9510e2bbd569455f800192021b8b498e"
DEFAULT_TOKENIZER = ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--batches-per-split", type=int, default=3)
    parser.add_argument("--roundtrip-samples", type=int, default=20)
    args = parser.parse_args()

    samples_path = args.dataset / "deduplicated.jsonl"
    split_path = args.dataset / "split_assignment.json"
    assignment = SplitAssignment.from_dict(json.loads(split_path.read_text(encoding="utf-8")))
    assignment.validate()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    vocab_size = tokenizer.vocab_size

    count_lines = 0
    split_of: Counter[str] = Counter()
    ids: set[str] = set()
    duplicate_ids = 0
    roundtrip_failures = 0
    roundtrip_checked = 0
    with samples_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            count_lines += 1
            sample_id = record["sample_id"]
            split = assignment.sample_to_split.get(sample_id)
            if split is None:
                raise SystemExit(f"sample missing from split assignment: {sample_id}")
            split_of[split] += 1
            if sample_id in ids:
                duplicate_ids += 1
            ids.add(sample_id)
            if roundtrip_checked < args.roundtrip_samples:
                text = record["text"]
                if tokenizer.decode(tokenizer.encode(text)) != text:
                    roundtrip_failures += 1
                roundtrip_checked += 1

    if count_lines != len(assignment.sample_to_split):
        raise SystemExit(
            f"record count {count_lines} != assignment size {len(assignment.sample_to_split)}"
        )
    if duplicate_ids:
        raise SystemExit(f"{duplicate_ids} duplicate sample ids in dataset")

    results: dict[str, dict[str, object]] = {}
    for split in ("train", "validation", "test"):
        batches = []
        seen_ids: set[str] = set()
        for index, batch in enumerate(
            iter_token_batches(
                samples_path,
                assignment,
                split,
                tokenizer,
                batch_size=args.batch_size,
                max_sequence_length=args.max_sequence_length,
                device=None,
            )
        ):
            if index >= args.batches_per_split:
                break
            lengths = [len(sequence) for sequence in batch.sequences]
            flat = [token for sequence in batch.sequences for token in sequence]
            seen_ids.update(batch.sample_ids)
            batches.append(
                {
                    "batch_size": len(batch.sequences),
                    "sequence_lengths": lengths,
                    "max_token_id": max(flat),
                    "min_token_id": min(flat),
                }
            )
            if max(flat) >= vocab_size:
                raise SystemExit(f"{split}: token id outside vocab (vocab={vocab_size})")
            if len(batch.sequences) > args.batch_size or max(lengths) > args.max_sequence_length:
                raise SystemExit(f"{split}: unexpected batch shape {lengths}")
        results[split] = {
            "batches": batches,
            "unique_sample_ids_in_first_batches": len(seen_ids),
            "assigned_records": assignment.counts.get(split, 0),
        }

    provenance = assignment.provenance or {}
    sources = provenance.get("sources") or {}
    sources_per_split: Counter[str] = Counter()
    leaked = []
    for source_id, counts in sources.items():
        active = [split for split, count in counts.items() if int(count) > 0]
        if len(active) > 1:
            leaked.append({"source_id": source_id, "splits": active})
        sources_per_split.update(active)
    report = {
        "dataset": str(args.dataset),
        "dataset_version": assignment.dataset_version,
        "split_id": assignment.split_id,
        "manifest_id": assignment.manifest_id,
        "source_isolation_requested": assignment.config.prevent_source_leakage,
        "source_isolation_applied": provenance.get("source_leakage_applied"),
        "split_mode": provenance.get("mode"),
        "sources_with_multiple_splits": leaked,
        "records": count_lines,
        "split_counts_observed": dict(split_of),
        "split_counts_declared": dict(assignment.counts),
        "actual_ratios": provenance.get("actual_ratios"),
        "source_count": len(sources),
        "sources_per_split": dict(sources_per_split),
        "vocab_size": vocab_size,
        "max_sequence_length": args.max_sequence_length,
        "roundtrip_checked": roundtrip_checked,
        "roundtrip_failures": roundtrip_failures,
        "splits": results,
        "training_steps_started": 0,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
