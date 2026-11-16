"""Execute MBPP and HumanEval canonical solutions in the isolated WSL2 sandbox.

The host only writes text. Solutions and tests are copied into the WSL2 VM and
run as ``nobody`` with private network/mount namespaces, /mnt masked, a 512 MB
address-space limit and a 12 s per-task timeout. Results are recorded per task.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "studio/workspace/external"
DEFAULT_WORKSPACE = ROOT / "studio/workspace/verified_tasks_sandbox"
DEFAULT_OUTPUT = EXTERNAL / "verified_tasks_results.json"
MAX_FILE_BYTES = 2 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_tests(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError(f"test_list is not a list: {type(parsed)}")
    return [str(item) for item in parsed]


def load_mbpp(splits: dict[int, str]) -> list[dict]:
    rows = [
        json.loads(line)
        for line in (EXTERNAL / "mbpp/mbpp.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    selected = []
    for row in rows:
        task_id = int(row["task_id"])
        split = splits.get(task_id)
        if split is None:
            continue
        selected.append(
            {
                "task_id": f"mbpp_{split}_{task_id}",
                "dataset": "mbpp",
                "split": split,
                "source_id": task_id,
                "prompt": row["text"].strip(),
                "solution": row["code"].replace("\r\n", "\n").replace("\r", "\n"),
                "prelude": row["test_setup_code"].replace("\r\n", "\n"),
                "tests": parse_tests(row["test_list"]),
            }
        )
    return selected


def load_humaneval() -> list[dict]:
    with gzip.open(EXTERNAL / "human-eval/HumanEval.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    selected = []
    for row in rows:
        safe_id = str(row["task_id"]).replace("/", "_")
        selected.append(
            {
                "task_id": f"humaneval_dev_{safe_id}",
                "dataset": "human-eval",
                "split": "dev",
                "source_id": row["task_id"],
                "prompt": row["prompt"],
                "solution": row["prompt"] + row["canonical_solution"],
                "prelude": "",
                "tests": [row["test"] + f"\n\ncheck({row['entry_point']})\n"],
            }
        )
    return selected


def wsl_path(path: Path) -> str:
    text = path.resolve().as_posix()
    return "/mnt/" + text[0].lower() + text[2:]


def build_workspace(workspace: Path, tasks: list[dict]) -> None:
    if workspace.exists():
        shutil.rmtree(workspace)
    tasks_root = workspace / "tasks"
    tasks_root.mkdir(parents=True)
    spec = []
    for task in tasks:
        directory = tasks_root / task["task_id"]
        directory.mkdir()
        (directory / "sol.py").write_bytes(task["solution"].encode("utf-8"))
        if task["prelude"].strip():
            (directory / "prelude.py").write_bytes(task["prelude"].encode("utf-8"))
        (directory / "test.py").write_bytes(("\n".join(task["tests"]) + "\n").encode("utf-8"))
        for path in directory.iterdir():
            if path.is_file() and path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError(f"Sandbox file too large: {path}")
        spec.append({"task_id": task["task_id"], "dir": f"tasks/{task['task_id']}"})
    (workspace / "tasks.json").write_bytes(json.dumps(spec, indent=2).encode("utf-8") + b"\n")
    for name in ("python_sandbox_harness.py", "python_sandbox_runner.py"):
        shutil.copyfile(ROOT / "scripts" / name, workspace / name)
    script = f"""#!/bin/bash
set -euo pipefail
SRC="{wsl_path(workspace)}"
DEST="/tmp/nyxo_verified_tasks"
rm -rf "$DEST"
mkdir -p "$DEST"
cp -r "$SRC"/. "$DEST"/
chmod -R a+rwX "$DEST"
ulimit -v 524288 || true
ulimit -u 128 || true
ulimit -f 4096 || true
unshare -n -m --propagation private bash -c "mount -t tmpfs tmpfs /mnt; cd $DEST; setpriv --reuid=65534 --regid=65534 --clear-groups /usr/bin/python3 -I python_sandbox_harness.py"
"""
    (workspace / "run_sandbox.sh").write_bytes(script.replace("\r\n", "\n").encode("utf-8"))


def run_sandbox(workspace: Path, distro: str) -> dict:
    completed = subprocess.run(
        ["wsl.exe", "-d", distro, "-u", "root", "--", "bash", wsl_path(workspace) + "/run_sandbox.sh"],
        capture_output=True,
        text=True,
        timeout=1800,
        encoding="utf-8",
        errors="replace",
    )
    lines = [line.strip() for line in (completed.stdout or "").strip().splitlines() if line.strip()]
    if completed.returncode != 0 or not lines:
        raise RuntimeError(
            f"Sandbox failed (exit {completed.returncode}): {(completed.stderr or '')[-800:]}"
        )
    return json.loads(lines[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=DEFAULT_WORKSPACE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--distro", default="Ubuntu-24.04")
    args = parser.parse_args()

    mbpp = load_mbpp(
        {
            **{i: "train" for i in range(11, 511)},
            **{i: "train" for i in range(601, 975)},
            **{i: "dev" for i in range(511, 601)},
        }
    )
    humaneval = load_humaneval()
    tasks = mbpp + humaneval
    build_workspace(args.workspace, tasks)
    results = run_sandbox(args.workspace, args.distro)

    records = []
    for task in tasks:
        outcome = results.get(task["task_id"]) or {
            "passed": False,
            "stage": "missing",
            "error": "no result",
        }
        records.append(
            {
                "task_id": task["task_id"],
                "dataset": task["dataset"],
                "split": task["split"],
                "source_id": task["source_id"],
                "passed": bool(outcome.get("passed")),
                "stage": outcome.get("stage"),
                "error": outcome.get("error"),
            }
        )
    by_group: dict[str, list[bool]] = {}
    for record in records:
        by_group.setdefault(f"{record['dataset']}:{record['split']}", []).append(record["passed"])
    summary = {
        group: {
            "tasks": len(values),
            "passed": sum(values),
            "rate": round(sum(values) / len(values), 4),
        }
        for group, values in sorted(by_group.items())
    }
    report = {
        "acquired_manifest": "studio/workspace/external/verified_tasks_manifest.json",
        "acquired_manifest_sha256": sha256_file(EXTERNAL / "verified_tasks_manifest.json"),
        "runner_sha256": sha256_file(ROOT / "scripts/python_sandbox_runner.py"),
        "harness_sha256": sha256_file(ROOT / "scripts/python_sandbox_harness.py"),
        "sandbox": {
            "engine": "WSL2",
            "distro": args.distro,
            "user": "nobody (65534)",
            "network": "private network namespace",
            "mounts": "/mnt masked with tmpfs",
            "per_task_timeout_seconds": 12,
            "host_execution": False,
        },
        "task_count": len(records),
        "summary": summary,
        "failure_stages": {},
        "records": records,
    }
    stages: dict[str, int] = {}
    for record in records:
        if not record["passed"]:
            stages[record["stage"] or "unknown"] = stages.get(record["stage"] or "unknown", 0) + 1
    report["failure_stages"] = stages
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "verified", "summary": summary, "failure_stages": stages, "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
