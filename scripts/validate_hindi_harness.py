"""Validate the Hindi/Hinglish functional harness before it judges a model.

The MultiPL-E harness has the same property and the same guard: before any
model output is scored by it, hand-written correct solutions are pushed
through the exact production path and are required to pass. A harness that
cannot score a known-good answer is not a measuring instrument.

This script feeds the **reference solutions** from the authored task bank
through the real chain:

1. the solutions become the "completions" of a predictions file in exactly
   the shape ``scripts/evaluate_python_functional.py`` consumes;
2. the real executor assembles the sandbox and runs it in WSL2;
3. every executable task must pass.

The expected result is a perfect score on the executable tasks. A failure
means the harness is broken - a missing test plan, a task whose mode
mislabels the completion, a reference solution that does not actually run
in the sandbox - and the harness must be fixed before any model is
measured against it.

Usage::

    .venv/Scripts/python.exe scripts/validate_hindi_harness.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data.hindi_corpus import evaluation_tasks, evaluation_tests  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--distro", default="Ubuntu-24.04", help="WSL2 distribution for the sandbox"
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="sandbox directory (a temporary one by default)",
    )
    parser.add_argument(
        "--keep-workspace",
        action="store_true",
        help="do not delete the sandbox directory afterwards",
    )
    return parser.parse_args()


def build_reference_predictions(
    tasks: list[dict], plans: dict[str, dict], solutions: dict[str, str]
) -> dict:
    """Turn the reference solutions into a predictions file.

    The shape is the one ``scripts/evaluate_python_functional.py`` reads:
    a ``checkpoints`` list with ``records`` carrying ``task_id`` and
    ``completion``.
    """

    records = []
    for task in tasks:
        records.append(
            {
                "task_id": task["task_id"],
                "sample_id": task["task_id"],
                # The reference solution, executed as the solution module.
                # Every task is present, exactly as a real generation run
                # would produce a completion for every task - the
                # non-Python ones are simply not executable and are
                # reported as such rather than dropped.
                "completion": solutions[task["source_task_id"]],
            }
        )
    return {
        "suite": "hindi_reference_validation",
        "decoding": {"note": "reference solutions, not model output"},
        "checkpoints": [
            {
                "label": "reference-solutions",
                "path": "src/training/data/hindi_corpus.py",
                "sha256": "authored",
                "add_bos": True,
                "repetition_penalty": 1.1,
                "records": records,
            }
        ],
    }


def main() -> int:
    args = parse_args()

    from src.training.data.hindi_corpus import TASKS

    solutions = {task.id: task.solution for task in TASKS}

    tasks = evaluation_tasks()
    plans = evaluation_tests()
    predictions = build_reference_predictions(tasks, plans, solutions)

    workspace = args.workspace or Path(tempfile.mkdtemp(prefix="nyxo-hindi-validate-"))
    workspace.mkdir(parents=True, exist_ok=True)

    predictions_path = workspace / "reference_predictions.json"
    predictions_path.write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    suite_path = ROOT / "docs/evaluation/hindi_benchmark.json"
    report_path = workspace / "reference_functional.json"

    command = [
        sys.executable,
        str(ROOT / "scripts/evaluate_python_functional.py"),
        "--predictions", str(predictions_path),
        "--tasks", str(suite_path),
        "--tests", str(ROOT / "scripts/hindi_sandbox_tests.py"),
        "--output", str(report_path),
        "--workspace", str(workspace / "sandbox"),
        "--distro", args.distro,
        "--allow-unexecutable",
    ]

    completed = subprocess.run(command, cwd=str(ROOT))
    if completed.returncode != 0:
        print("the functional executor failed", flush=True)
        return completed.returncode

    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected = len(plans)
    passed = report["passed"]
    total = report["task_count"]

    by_register = report.get("by_register", {})
    print(json.dumps(
        {
            "stage": "run",
            "expected_passed": expected,
            "passed": passed,
            "total": total,
            "by_register": by_register,
            "failure_stages": report.get("failure_stages", {}),
        },
        indent=2,
        ensure_ascii=False,
    ), flush=True)

    if passed != expected or total != expected:
        print(
            "VALIDATION FAILED: the reference solutions must pass every "
            "executable task, and every executable task must be run.",
            flush=True,
        )
        return 1

    print(
        f"VALIDATION PASSED: {passed}/{total} reference solutions executed "
        "and passed through the production path.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
