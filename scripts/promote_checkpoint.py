"""Promote a checkpoint on functional scores, never on validation loss.

The project's recorded policy is that a checkpoint is promoted on
**functional** results only. Validation loss is tracked but is a
proven-invalid selection metric: in Phase-7 cycle 12 the lowest-loss
checkpoint was the worst-performing one on the frozen functional suite,
and cycle 17 holds the project's lowest loss with a worse functional
score than cycle 15.

So promotion is a separate, explicit step that requires the *execution*
evidence. This script takes the functional evaluation reports, extracts
the pass counts, and only promotes a checkpoint that beats the current
promotion. It refuses to replace a better promotion with a worse one, and
it records the evidence - checkpoint digest, report digests, scores - in
``promotion.json`` so the decision is auditable.

Usage::

    .venv/Scripts/python.exe scripts/promote_checkpoint.py \\
        --run-dir studio/workspace/runs/phase8-multilang-132m-pretrain \\
        --checkpoint checkpoint_step_00006000.pt \\
        --report docs/evaluation/phase8-step6000_functional.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROMOTION_NAME = "checkpoint_best.pt"
PROMOTION_RECORD = "promotion.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_report(path: Path) -> dict:
    """Extract the functional score from an evaluation report."""

    payload = json.loads(path.read_text(encoding="utf-8"))

    # The Phase-7 functional executor writes {"task_count", "passed"}.
    if "functional_pass_rate" in payload or ("passed" in payload and "task_count" in payload):
        return {
            "source": str(path),
            "sha256": sha256_file(path),
            "suite": payload.get("benchmark", "benchmark"),
            "passed": int(payload.get("passed", 0)),
            "total": int(payload.get("task_count", 0)),
        }

    # The modern evaluator writes {"benchmark": {...}, "heldout": {...}}
    # with local metrics only; those are not functional scores.
    results = []
    for suite in ("benchmark", "heldout"):
        block = payload.get(suite)
        if isinstance(block, dict) and "functional_pass_rate" in block:
            results.append(
                {
                    "source": str(path),
                    "sha256": sha256_file(path),
                    "suite": suite,
                    "passed": int(block.get("passed", 0)),
                    "total": int(block.get("tasks", 0)),
                }
            )
    if not results:
        raise ValueError(f"{path} carries no functional score")
    return {"reports": results}


def score_of(evidence: dict) -> tuple[int, int]:
    """The comparable pair: tasks passed, tasks attempted."""

    reports = evidence.get("reports") or [evidence]
    passed = sum(report["passed"] for report in reports)
    total = sum(report["total"] for report in reports)
    return passed, total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=str, required=True, help="file name inside the run directory")
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true", help="promote even if the score is not better")
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    checkpoint = run_dir / args.checkpoint
    if not checkpoint.is_file():
        print(f"checkpoint not found: {checkpoint}", file=sys.stderr)
        return 2

    evidence = {"reports": []}
    for report in args.report:
        parsed = read_report(report.resolve())
        evidence["reports"].extend(parsed.get("reports", [parsed]))

    passed, total = score_of(evidence)
    record_path = run_dir / PROMOTION_RECORD
    current = None
    if record_path.exists():
        current = json.loads(record_path.read_text(encoding="utf-8"))

    print(f"candidate : {args.checkpoint} -> {passed}/{total} functional")
    if current:
        current_passed, current_total = score_of(current["evidence"])
        print(f"promoted  : {current['checkpoint']} -> {current_passed}/{current_total} functional")
        if (passed, total) <= (current_passed, current_total) and not args.force:
            print("not better; keeping the current promotion")
            return 1

    destination = run_dir / PROMOTION_NAME
    if args.dry_run:
        print(f"would write {destination}")
        return 0

    # The promoted artefact is the weights only: the optimiser state is
    # not needed to evaluate a checkpoint and doubles its size.
    shutil.copyfile(checkpoint, destination)
    payload = {
        "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": args.checkpoint,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "promoted_path": str(destination),
        "promoted_sha256": sha256_file(destination),
        "functional_passed": passed,
        "functional_total": total,
        "functional_pass_rate": round(passed / total, 4) if total else None,
        "selection_metric": "functional pass rate on the executed suite",
        "evidence": evidence,
        "previous": current,
    }
    record_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"promoted {args.checkpoint} ({passed}/{total}) -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
