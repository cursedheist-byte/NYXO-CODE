"""Verify the Python benchmark never appears in curriculum training or validation data.

Read-only. Compares every benchmark expected answer, and the first line of every
benchmark prompt, against the responses of every curriculum record in both splits.
Exits non-zero when any overlap is found.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_DATASET = ROOT / "studio/workspace/datasets/nyxo-code-python-curriculum-v1"


def normalize(text: str) -> str:
    return " ".join(text.split())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/evaluation/phase7_python_benchmark_independence.json",
    )
    args = parser.parse_args()
    args.benchmark = args.benchmark.resolve()
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    expected = {normalize(task["expected"]) for task in benchmark["tasks"]}
    instructions = {
        task["task_id"]: normalize(task["prompt"].split("### Input:")[0].split("### Instruction:")[-1])
        for task in benchmark["tasks"]
        if task["prompt"].startswith("### Instruction:")
    }

    splits: dict[str, dict] = {}
    exact_matches: list[dict] = []
    instruction_matches: list[dict] = []
    for split_name in ("train", "validation"):
        path = args.dataset / f"{split_name}.jsonl"
        count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                count += 1
                response = normalize(record["response"])
                if response in expected:
                    exact_matches.append(
                        {
                            "split": split_name,
                            "sample_id": record["sample_id"],
                            "task_type": record["task_type"],
                            "response": response,
                        }
                    )
                normalized_prompt = normalize(record["prompt"])
                for task_id, instruction in instructions.items():
                    if instruction and instruction in normalized_prompt:
                        instruction_matches.append(
                            {"split": split_name, "sample_id": record["sample_id"], "task_id": task_id}
                        )
        splits[split_name] = {"records": count}

    summary = {
        "benchmark": str(args.benchmark.relative_to(ROOT)),
        "benchmark_suite": benchmark.get("suite"),
        "dataset": str(args.dataset.relative_to(ROOT)),
        "splits": splits,
        "expected_answers_checked": len(expected),
        "exact_response_matches": len(exact_matches),
        "instruction_prompt_matches": len(instruction_matches),
        "exact_match_examples": exact_matches[:10],
        "instruction_match_examples": instruction_matches[:10],
        "passed": not exact_matches and not instruction_matches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("passed", "exact_response_matches", "instruction_prompt_matches")}))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
