"""Export one frozen split's texts as a tokenizer-training corpus.

Keeps tokenizer vocabulary training inside the split used for model training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data.splitting import SplitAssignment  # noqa: E402

DATASET_DIR = ROOT / "studio/workspace/datasets/9510e2bbd569455f800192021b8b498e"
PROCESSED_PATH = DATASET_DIR / "deduplicated.jsonl"
SPLIT_PATH = DATASET_DIR / "split_assignment.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="train", choices=("train", "validation", "test"))
    parser.add_argument("--processed", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--split-file", type=Path, default=SPLIT_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    assignment = SplitAssignment.load(args.split_file)
    wanted = {sid for sid, split in assignment.sample_to_split.items() if split == args.split}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    chars = 0
    with args.processed.open("r", encoding="utf-8") as source, args.output.open(
        "w", encoding="utf-8"
    ) as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["sample_id"] not in wanted:
                continue
            text = record["text"]
            target.write(json.dumps({"sample_id": record["sample_id"], "text": text}, ensure_ascii=False) + "\n")
            written += 1
            chars += len(text)
            if args.max_samples is not None and written >= args.max_samples:
                break

    if written == 0:
        raise ValueError(f"No samples found for split {args.split}")
    print(json.dumps({
        "split": args.split,
        "samples": written,
        "characters": chars,
        "output": str(args.output),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
