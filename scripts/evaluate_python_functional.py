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


def load_tests() -> dict:
    path = ROOT / "scripts/python_sandbox_tests.py"
    spec = importlib.util.spec_from_file_location("python_sandbox_tests", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load sandbox tests")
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
) -> list[dict]:
    if sandbox.exists():
        shutil.rmtree(sandbox)
    tasks_root = sandbox / "tasks"
    tasks_root.mkdir(parents=True)
    records = {record["task_id"]: record for record in checkpoint["records"]}
    spec: list[dict] = []
    missing = []
    for task in doc["tasks"]:
        task_id = task["task_id"]
        record = records.get(task_id)
        if record is None:
            missing.append(task_id)
            continue
        plan = tests.get(task_id)
        if plan is None:
            missing.append(task_id)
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
            solution = task["prompt"] + code if task["mode"] == "completion" else code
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
    return spec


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
    args = parser.parse_args()
    args.predictions = args.predictions.resolve()
    args.tasks = args.tasks.resolve()
    args.output = args.output.resolve()

    doc = json.loads(args.tasks.read_text(encoding="utf-8"))
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    checkpoint = predictions["checkpoints"][args.checkpoint_index]
    tests = load_tests()

    sandbox = args.workspace.resolve()
    spec = build_sandbox(sandbox, doc, checkpoint, tests)
    write_launcher(sandbox, args.distro)
    results, diagnostics = run_sandbox(sandbox, args.distro)

    categories = {task["task_id"]: task["category"] for task in doc["tasks"]}
    records = []
    for task in doc["tasks"]:
        task_id = task["task_id"]
        outcome = results.get(task_id) or {"passed": False, "stage": "missing", "error": "no result"}
        records.append(
            {
                "task_id": task_id,
                "category": task["category"],
                "level": task["level"],
                "mode": task["mode"],
                "passed": bool(outcome.get("passed")),
                "stage": outcome.get("stage"),
                "error": outcome.get("error"),
            }
        )
    by_category: dict[str, list[bool]] = {}
    for record in records:
        by_category.setdefault(record["category"], []).append(record["passed"])
    stage_counts = Counter(record["stage"] for record in records if not record["passed"])
    total = len(records)
    passed = sum(record["passed"] for record in records)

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
            "path": "scripts/python_sandbox_tests.py",
            "sha256": sha256_file(ROOT / "scripts/python_sandbox_tests.py"),
            "provenance": "Authored from benchmark prompts and expected behaviour before evaluation; never derived from model output.",
        },
        "task_count": total,
        "executed": len(spec),
        "passed": passed,
        "functional_pass_rate": round(passed / total, 4) if total else None,
        "by_category": {
            name: {"tasks": len(items), "passed": sum(items), "rate": round(sum(items) / len(items), 4)}
            for name, items in sorted(by_category.items())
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
