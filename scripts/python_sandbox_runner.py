"""Execute one benchmark completion plus its curated tests inside the sandbox.

Runs as an unprivileged user inside the WSL2 VM (no network namespace, /mnt
masked). It never touches the Windows host; output is a single JSON line.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import io
import json
import os
import sys
import traceback


def main() -> int:
    task_dir = os.path.abspath(sys.argv[1])
    os.chdir(task_dir)
    sys.path.insert(0, task_dir)

    stage = "load"
    stdout = ""
    ns: dict = {"__name__": "__main__", "__file__": os.path.join(task_dir, "sol.py")}
    try:
        prelude_path = os.path.join(task_dir, "prelude.py")
        if os.path.exists(prelude_path):
            with open(prelude_path, encoding="utf-8") as handle:
                exec(compile(handle.read(), prelude_path, "exec"), ns)

        sol_path = os.path.join(task_dir, "sol.py")
        if os.path.exists(sol_path):
            with open(sol_path, encoding="utf-8") as handle:
                source = handle.read()
            stage = "parse"
            tree = ast.parse(source)
            stage = "exec"
            if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
                source = "_result = (" + source.strip() + ")\n"
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                exec(compile(source, sol_path, "exec"), ns)
            stdout = buffer.getvalue()

        ns["_stdout"] = stdout

        def find_arity(count: int) -> list:
            found = []
            for key, value in ns.items():
                if key.startswith("_") or not inspect.isfunction(value):
                    continue
                if value.__globals__ is not ns:
                    continue
                parameters = [
                    parameter
                    for parameter in inspect.signature(value).parameters.values()
                    if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
                ]
                if len(parameters) == count:
                    found.append(value)
            return found

        def passes(candidates: list, checker) -> bool:
            for candidate in candidates:
                try:
                    if checker(candidate):
                        return True
                except Exception:
                    continue
            return False

        ns["_find_arity"] = find_arity
        ns["_passes"] = passes
        stage = "test"
        test_path = os.path.join(task_dir, "test.py")
        with open(test_path, encoding="utf-8") as handle:
            tests = handle.read()
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(tests, test_path, "exec"), ns)
        result = {"passed": True, "stage": "done", "error": None}
    except BaseException as exc:  # noqa: BLE001 - untrusted code raises anything
        result = {
            "passed": False,
            "stage": stage,
            "error": f"{type(exc).__name__}: {exc}"[:300],
            "traceback": traceback.format_exc().strip().splitlines()[-1][:300],
        }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
