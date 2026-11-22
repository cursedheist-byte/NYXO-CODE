"""Score benchmark completions functionally inside an isolated WSL2 sandbox.

The Windows host only writes text. Every completion, its prelude and the curated
tests are copied into the WSL2 VM, then executed as ``nobody`` inside private
network and mount namespaces with ``/mnt`` masked, a 512 MB address-space limit
and a 12 s per-task timeout. No generated code runs on the Windows filesystem.

Tests live in ``scripts/python_sandbox_tests.py`` and were authored from the
benchmark specification (prompts and expected behaviour), never from model
output. Coverage is all 39 tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "docs/evaluation/phase7_python_benchmark_functional_sandbox.json"
DEFAULT_WORKSPACE = ROOT / "studio/workspace/eval_sandbox"
FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
MAX_FILE_BYTES = 2 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_fence(text: str) -> str:
    match = FENCE.search(text)
    return match.group(1) if match else text


def load_tests(path: Path | None = None) -> dict:
    """Load the sandbox test plan.

    The default is the 39-task English benchmark's plan. The Hindi and
    Hinglish suite has its own plan in ``scripts/hindi_sandbox_tests.py``;
    it is selected with ``--tests``.
    """

    target = path or (ROOT / "scripts/python_sandbox_tests.py")
    spec = importlib.util.spec_from_file_location("sandbox_tests", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load sandbox tests from {target}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TESTS


def wsl_path(path: Path) -> str:
    text = path.resolve().as_posix()
    return "/mnt/" + text[0].lower() + text[2:]


def build_sandbox(
    sandbox: Path,
    doc: dict,
    checkpoint: dict,
    tests: dict,
    allow_unexecutable: bool = False,
) -> tuple[list[dict], list[str]]:
    """Lay out the sandbox.

    Returns the task spec and the list of tasks that have no test plan.
    A task without a plan is **not executable** - the suite author did not
    provide a way to check it. It is reported as ``execution: unavailable``
    and never as a failure, because "we cannot run this" and "the model got
    it wrong" are different facts. The English benchmark has a plan for
    every task, so a missing plan there is an error unless the caller
    explicitly allows it.
    """

    if sandbox.exists():
        shutil.rmtree(sandbox)
    tasks_root = sandbox / "tasks"
    tasks_root.mkdir(parents=True)
    records = {record["task_id"]: record for record in checkpoint["records"]}
    spec: list[dict] = []
    missing: list[str] = []
    unexecutable: list[str] = []
    for task in doc["tasks"]:
        task_id = task["task_id"]
        record = records.get(task_id)
        if record is None:
            missing.append(task_id)
            continue
        plan = tests.get(task_id)
        if plan is None:
            unexecutable.append(task_id)
            continue
        directory = tasks_root / task_id
        directory.mkdir()
        completion = record["completion"]
        code = strip_fence(completion)
        if plan.get("entry") == "package_init":
            package = directory / "mypkg"
            package.mkdir()
            (package / "__init__.py").write_bytes(code.encode("utf-8"))
        else:
            solution = task["prompt"] + code if task.get("mode") == "completion" else code
            (directory / "sol.py").write_bytes(solution.encode("utf-8"))
        if plan.get("prelude"):
            (directory / "prelude.py").write_bytes(plan["prelude"].encode("utf-8"))
        (directory / "test.py").write_bytes(plan["test"].encode("utf-8"))
        for name, content in (plan.get("files") or {}).items():
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content.encode("utf-8"))
        for path in directory.rglob("*"):
            if path.is_file() and path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"Sandbox file too large: {path}")
        spec.append({"task_id": task_id, "dir": f"tasks/{task_id}"})
    (sandbox / "tasks.json").write_bytes(json.dumps(spec, indent=2).encode("utf-8") + b"\n")
    for name in ("python_sandbox_harness.py", "python_sandbox_runner.py"):
        shutil.copyfile(ROOT / "scripts" / name, sandbox / name)
    if missing:
        raise ValueError(f"Uncovered benchmark tasks: {missing}")
    if unexecutable and not allow_unexecutable:
        raise ValueError(
            f"Tasks without a test plan: {unexecutable[:8]}"
            f"{' ...' if len(unexecutable) > 8 else ''}. "
            "Pass --allow-unexecutable to report them as unavailable instead."
        )
    return spec, unexecutable


def write_launcher(sandbox: Path, distro: str) -> None:
    script = f"""#!/bin/bash
set -euo pipefail
SRC="{wsl_path(sandbox)}"
DEST="/tmp/nyxo_python_sandbox"
rm -rf "$DEST"
mkdir -p "$DEST"
cp -r "$SRC"/. "$DEST"/
chmod -R a+rwX "$DEST"
ulimit -v 524288 || true
ulimit -u 128 || true
ulimit -f 4096 || true
unshare -n -m --propagation private bash -c "mount -t tmpfs tmpfs /mnt; cd $DEST; setpriv --reuid=65534 --regid=65534 --clear-groups /usr/bin/python3 -I python_sandbox_harness.py"
"""
    (sandbox / "run_sandbox.sh").write_bytes(script.replace("\r\n", "\n").encode("utf-8"))


def wsl_version(distro: str) -> str:
    completed = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "python3", "--version"],
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )
    return (completed.stdout or completed.stderr).strip()


def run_sandbox(sandbox: Path, distro: str) -> tuple[dict, dict]:
    completed = subprocess.run(
        ["wsl.exe", "-d", distro, "-u", "root", "--", "bash", wsl_path(sandbox) + "/run_sandbox.sh"],
        capture_output=True,
        text=True,
        timeout=900,
        encoding="utf-8",
        errors="replace",
    )
    lines = [line.strip() for line in (completed.stdout or "").strip().splitlines() if line.strip()]
    if completed.returncode != 0 or not lines:
        raise RuntimeError(
            f"Sandbox failed (exit {completed.returncode}): {(completed.stderr or '')[-800:]}"
        )
    payload = json.loads(lines[-1])
    diagnostics = {"exit_code": completed.returncode, "stderr_tail": (completed.stderr or "")[-800:]}
    return payload, diagnostics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--checkpoint-index", type=int, default=0)
    parser.add_argument(
        "--tests",
        type=Path,
        default=None,
        help="sandbox test plan module (default: scripts/python_sandbox_tests.py)",
    )
    parser.add_argument(
        "--allow-unexecutable",
        action="store_true",
        help=(
            "report tasks without a test plan as 'execution: unavailable' "
            "instead of failing; used by the Hindi/Hinglish suite, whose "
            "non-Python tasks cannot be executed in a Python sandbox"
        ),
    )
    args = parser.parse_args()
    args.predictions = args.predictions.resolve()
    args.tasks = args.tasks.resolve()
    args.output = args.output.resolve()

    doc = json.loads(args.tasks.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    checkpoint = predictions["checkpoints"][args.checkpoint_index]
    tests = load_tests(args.tests)

    sandbox = args.workspace.resolve()
    spec, unexecutable = build_sandbox(
        sandbox, doc, checkpoint, tests, allow_unexecutable=args.allow_unexecutable
    )
    write_launcher(sandbox, args.distro)
    results, diagnostics = run_sandbox(sandbox, args.distro)

    categories = {task["task_id"]: task["category"] for task in doc["tasks"]}
    records = []
    registers = {task["task_id"]: task.get("register") for task in doc["tasks"]}
    unexecutable_set = set(unexecutable)
    for task in doc["tasks"]:
        task_id = task["task_id"]
        if task_id in unexecutable_set:
            # Not executable: reported as unavailable, never as a failure.
            records.append(
                {
                    "task_id": task_id,
                    "category": task.get("category", "unspecified"),
                    "level": task.get("level", "unspecified"),
                    "mode": task.get("mode", "full"),
                    "register": registers.get(task_id),
                    "passed": None,
                    "stage": "unavailable",
                    "error": "no test plan; the task cannot be executed in this sandbox",
                }
            )
            continue
        outcome = results.get(task_id) or {"passed": False, "stage": "missing", "error": "no result"}
        records.append(
            {
                "task_id": task_id,
                "category": task.get("category", "unspecified"),
                "level": task.get("level", "unspecified"),
                "mode": task.get("mode", "full"),
                "register": registers.get(task_id),
                "passed": bool(outcome.get("passed")),
                "stage": outcome.get("stage"),
                "error": outcome.get("error"),
            }
        )
    executable_records = [record for record in records if record["passed"] is not None]
    by_category: dict[str, list[bool]] = {}
    for record in executable_records:
        by_category.setdefault(record["category"], []).append(record["passed"])
    stage_counts = Counter(record["stage"] for record in executable_records if not record["passed"])
    total = len(executable_records)
    passed = sum(record["passed"] for record in executable_records)

    # The Hindi/Hinglish suite carries a register per task. The English
    # tasks are the control, so the score is reported per register and the
    # gap between English and Hindi is the measurement.
    by_register: dict[str, list[bool]] = {}
    for record in executable_records:
        if record["register"]:
            by_register.setdefault(record["register"], []).append(record["passed"])

    test_source = args.tests or (ROOT / "scripts/python_sandbox_tests.py")
    report = {
        "benchmark": str(args.tasks.relative_to(ROOT)) if args.tasks.is_relative_to(ROOT) else str(args.tasks),
        "benchmark_sha256": sha256_file(args.tasks),
        "predictions": str(args.predictions.relative_to(ROOT)) if args.predictions.is_relative_to(ROOT) else str(args.predictions),
        "predictions_sha256": sha256_file(args.predictions),
        "checkpoint_label": checkpoint["label"],
        "checkpoint_path": checkpoint["path"],
        "checkpoint_sha256": checkpoint["sha256"],
        "add_bos": checkpoint["add_bos"],
        "repetition_penalty": checkpoint["repetition_penalty"],
        "sandbox": {
            "engine": "WSL2",
            "distro": args.distro,
            "python": wsl_version(args.distro),
            "user": "nobody (65534)",
            "network": "private network namespace; loopback only",
            "mounts": "/mnt masked with tmpfs; code runs from /tmp copy",
            "address_space_limit_mb": 512,
            "process_limit": 128,
            "file_size_limit_mb": 2,
            "per_task_timeout_seconds": 12,
            "host_execution": False,
            "diagnostics": diagnostics,
        },
        "test_source": {
            "path": str(test_source.relative_to(ROOT)) if test_source.is_relative_to(ROOT) else str(test_source),
            "sha256": sha256_file(test_source),
            "provenance": "Authored from benchmark prompts and expected behaviour before evaluation; never derived from model output.",
        },
        "task_count": total,
        "suite_task_count": len(records),
        "unexecutable_task_count": len(unexecutable),
        "unexecutable_tasks": sorted(unexecutable),
        "executed": len(spec),
        "passed": passed,
        "functional_pass_rate": round(passed / total, 4) if total else None,
        "by_category": {
            name: {"tasks": len(items), "passed": sum(items), "rate": round(sum(items) / len(items), 4)}
            for name, items in sorted(by_category.items())
        },
        "by_register": {
            name: {"tasks": len(items), "passed": sum(items), "rate": round(sum(items) / len(items), 4)}
            for name, items in sorted(by_register.items())
        },
        "failure_stages": dict(stage_counts),
        "records": records,
        "limitations": [
            "The 12 s timeout and 512 MB limit are generous for these short tasks but can fail pathological completions.",
            "Tests check the behaviour stated in each benchmark prompt; alternative valid designs that rename unnamed helpers may fail.",
            "Completion-mode tasks are tested by concatenating the prompt prefix with the generated continuation.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "functional_sandbox",
                "checkpoint": checkpoint["label"],
                "passed": passed,
                "total": total,
                "functional_pass_rate": report["functional_pass_rate"],
                "failure_stages": dict(stage_counts),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
