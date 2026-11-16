"""Build an in-distribution probe from curriculum validation instruction records.

Read-only. The probe reuses the benchmark evaluator so the same metrics
(non-empty, syntax, expected containment, repetition) are reported for answers
the model saw the same *distribution* of, but no training record.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "studio/workspace/datasets/nyxo-code-python-curriculum-v1"
DEFAULT_OUTPUT = ROOT / "docs/evaluation/phase7_python_curriculum_probe.json"
PROBE_TYPES = {"exercise", "test", "debug", "project", "instruction"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=4242)
    args = parser.parse_args()

    candidates: list[dict] = []
    with (args.dataset / "validation.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["task_type"] not in PROBE_TYPES:
                continue
            candidates.append(record)
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    selected = candidates[: args.count]

    tasks = [
        {
            "task_id": record["sample_id"],
            "category": record["category"],
            "level": record["level"],
            "mode": "instruction",
            "prompt": record["prompt"],
            "expected": record["response"],
        }
        for record in selected
    ]
    doc = {
        "suite": "phase7-python-curriculum-probe-v1",
        "source_dataset": str(args.dataset.relative_to(ROOT)),
        "source_split": "validation",
        "seed": args.seed,
        "task_count": len(tasks),
        "categories": sorted({task["category"] for task in tasks}),
        "notes": (
            "In-distribution probe: prompts and expected answers come from the curriculum "
            "validation split, never used for training. Expected answers are not executed."
        ),
        "tasks": tasks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "probe_written", "tasks": len(tasks), "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
