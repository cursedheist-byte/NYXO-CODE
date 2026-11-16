"""Trusted orchestrator executed inside the WSL2 sandbox.

Each task runs in its own child process with a hard timeout, so a hanging or
crashing completion cannot stall the suite. The child (and everything it
executes) shares the sandbox's private network and mount namespaces.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys


def main() -> int:
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "tasks.json"), encoding="utf-8") as handle:
        spec = json.load(handle)
    results: dict[str, dict] = {}
    for item in spec:
        task_id = item["task_id"]
        directory = os.path.join(root, item["dir"])
        command = [sys.executable, "-I", os.path.join(root, "python_sandbox_runner.py"), directory]
        environment = {
            "PATH": "/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "HOME": directory,
            "TMPDIR": directory,
        }
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=12,
                cwd=directory,
                env=environment,
            )
            lines = [line for line in completed.stdout.strip().splitlines() if line.strip()]
            results[task_id] = (
                json.loads(lines[-1])
                if lines
                else {
                    "passed": False,
                    "stage": "no_output",
                    "error": (completed.stderr or "")[-300:],
                }
            )
        except subprocess.TimeoutExpired:
            results[task_id] = {"passed": False, "stage": "timeout", "error": "exceeded 12s"}
    print(json.dumps(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
