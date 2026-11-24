"""Score a modern checkpoint on the 302-task held-out development split.

The held-out split is the project's primary comparison instrument: it was
never trained on, and the Phase-7 cycle-15 result on it (13/302 strict,
14/302 name-agnostic) is the number every later model has to beat.

The Phase-7 scorer (``scripts/evaluate_python_dev.py``) generated the
completions itself, from a Phase-7 checkpoint, so it could not score a
modern checkpoint's output. This script is the scoring half on its own:
it takes a predictions file in the format
``scripts/evaluate_modern.py`` writes and runs the **same** sandbox, the
**same** test bodies and the **same** alias rule that produced the
Phase-7 number, so the two are comparable.

Two task shapes are in the split and they are assembled differently:

* **human-eval** rows carry a raw code prompt, so the completion
  continues the prompt and the solution is ``prompt + completion``;
* **mbpp** and **authored** rows carry the instruction template, so the
  solution is the completion alone.

The **name-agnostic** score is the Phase-7 alias rule applied to the MBPP
rows: an MBPP prompt does not state the function name its test calls, so
strict scoring fails with ``NameError`` whenever the model picks a
different name. When the solution parses and defines exactly one
top-level function under another name, the scorer binds the expected name
to it and runs the same test body again.

Usage::

    .venv/Scripts/python.exe scripts/evaluate_heldout_functional.py \\
        --predictions docs/evaluation/phase8-v5-step1000_heldout_predictions.json \\
        --output docs/evaluation/phase8-v5-step1000_heldout_functional.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _extra in (ROOT, ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from evaluate_python_dev import alias_solution, strip_fence, syntax_ok  # noqa: E402
from verify_short_tasks import build_workspace, run_sandbox  # noqa: E402

DEFAULT_TASKS = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"


def assemble_solution(row: dict, completion: str) -> str:
    """The program that is scored for one task.

    Two task shapes are in the split and they are assembled differently:

    * **human-eval** rows carry a raw code prompt, so the completion
      continues the prompt and the scored program is
      ``prompt + completion``;
    * **mbpp** and **authored** rows carry the instruction template, so
      the completion is the whole program and is stripped of its fence.
    """

    if row["dataset"] == "human-eval":
        return row["prompt"] + completion
    return strip_fence(completion)


def alias_plan_for(row: dict, solution: str) -> tuple[str, str, str] | None:
    """The name-agnostic alias rule, applied to the MBPP rows only.

    An MBPP prompt does not state the function name its test calls, so a
    correct answer under a different name fails strictly with
    ``NameError``. The alias rule binds the expected name to the one
    function the solution defines. It returns ``None`` when the row is
    not an MBPP row, when the solution does not parse, or when it does
    not define exactly one top-level function - the strict result then
    stands.
    """

    if row["dataset"] != "mbpp":
        return None
    return alias_solution(solution, row["tests"], row["dataset"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--checkpoint-index", type=int, default=0)
    parser.add_argument(
        "--visibility",
        choices=("visible", "hidden", "all"),
        default="visible",
        help="the split the Phase-7 number was measured on (visible = 302 rows)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    rows = [
        json.loads(line)
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.visibility != "all":
        rows = [row for row in rows if row.get("visibility") == args.visibility]

    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    checkpoint = predictions["checkpoints"][args.checkpoint_index]
    completions = {
        record["sample_id"]: record.get("completion", "")
        for record in checkpoint["records"]
    }

    records = []
    sandbox_tasks = []
    alias_plan = []
    for row in rows:
        sample_id = row["sample_id"]
        completion = completions.get(sample_id, "")
        solution = assemble_solution(row, completion)

        alias = alias_plan_for(row, solution)

        record = {
            "sample_id": sample_id,
            "dataset": row["dataset"],
            "source_id": row.get("source_id"),
            "non_empty": bool(completion.strip()),
            "syntax_valid": syntax_ok(solution),
            "completion_tokens": len(strip_fence(completion).split()),
        }
        if alias:
            expected, defined, aliased = alias
            record["alias_expected_name"] = expected
            record["alias_defined_name"] = defined
            alias_plan.append(
                (
                    len(records),
                    {
                        "task_id": sample_id.replace(":", "_") + "_alias",
                        "solution": aliased,
                        "prelude": row.get("prelude", ""),
                        "tests": row["tests"],
                    },
                )
            )
        records.append(record)
        sandbox_tasks.append(
            {
                "task_id": sample_id.replace(":", "_"),
                "solution": solution,
                "prelude": row.get("prelude", ""),
                "tests": row["tests"],
            }
        )

    build_workspace(args.workspace, sandbox_tasks)
    results = run_sandbox(args.workspace, args.distro)
    for record, task in zip(records, sandbox_tasks):
        outcome = results.get(task["task_id"]) or {
            "passed": False,
            "stage": "missing",
            "error": "no result",
        }
        record["passed"] = bool(outcome.get("passed"))
        record["stage"] = outcome.get("stage")
        record["error"] = outcome.get("error")

    alias_results: dict[int, bool] = {}
    if alias_plan:
        alias_workspace = args.workspace.with_name(args.workspace.name + "_alias")
        build_workspace(alias_workspace, [task for _, task in alias_plan])
        raw_alias = run_sandbox(alias_workspace, args.distro)
        for index, task in alias_plan:
            outcome = raw_alias.get(task["task_id"]) or {
                "passed": False,
                "stage": "missing",
                "error": "no result",
            }
            alias_results[index] = bool(outcome.get("passed"))
            records[index]["alias_pass"] = bool(outcome.get("passed"))

    for index, record in enumerate(records):
        record["passed_name_agnostic"] = record["passed"] or alias_results.get(index, False)

    total = len(records)
    passed = sum(record["passed"] for record in records)
    passed_agnostic = sum(record["passed_name_agnostic"] for record in records)

    by_dataset: dict[str, list[bool]] = {}
    by_dataset_agnostic: dict[str, list[bool]] = {}
    for record in records:
        by_dataset.setdefault(record["dataset"], []).append(record["passed"])
        by_dataset_agnostic.setdefault(record["dataset"], []).append(
            record["passed_name_agnostic"]
        )

    report = {
        "suite": "phase7_python_heldout_v1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tasks_file": str(args.tasks),
        "visibility": args.visibility,
        "predictions": str(args.predictions),
        "checkpoint_label": checkpoint.get("label"),
        "checkpoint_path": checkpoint.get("path"),
        "checkpoint_sha256": checkpoint.get("sha256"),
        "task_count": total,
        "passed": passed,
        "functional_pass_rate": round(passed / total, 4) if total else None,
        "passed_name_agnostic": passed_agnostic,
        "functional_pass_rate_name_agnostic": (
            round(passed_agnostic / total, 4) if total else None
        ),
        "by_dataset": {
            name: {
                "tasks": len(items),
                "passed": sum(items),
                "rate": round(sum(items) / len(items), 4),
            }
            for name, items in sorted(by_dataset.items())
        },
        "by_dataset_name_agnostic": {
            name: {
                "tasks": len(items),
                "passed": sum(items),
                "rate": round(sum(items) / len(items), 4),
            }
            for name, items in sorted(by_dataset_agnostic.items())
        },
        "failure_stages": dict(
            Counter(record["stage"] for record in records if not record["passed"])
        ),
        "alias_tasks": len(alias_plan),
        "records": records,
        "baseline_to_beat": {
            "source": "phase7 cycle 15",
            "passed": 13,
            "passed_name_agnostic": 14,
            "total": 302,
            "note": "strict and name-agnostic scores on the 302 visible rows",
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "suite": report["suite"],
                "task_count": total,
                "passed": passed,
                "passed_name_agnostic": passed_agnostic,
                "functional_pass_rate": report["functional_pass_rate"],
                "by_dataset": report["by_dataset"],
                "failure_stages": report["failure_stages"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
