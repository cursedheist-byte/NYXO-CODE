"""Pytest fixtures: isolated workspace, local Git fixture repositories, client."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
NYXO_ROOT = BACKEND_ROOT.parent.parent
WORKSPACE = Path(tempfile.mkdtemp(prefix="nyxo-studio-test-"))

os.environ["NYXO_ROOT"] = str(NYXO_ROOT)
os.environ["NYXO_STUDIO_WORKSPACE"] = str(WORKSPACE)
os.environ["NYXO_STUDIO_CONFIG"] = str(WORKSPACE / "studio.json")
os.environ["NYXO_STUDIO_ALLOW_LOCAL_IMPORTS"] = "1"

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))


def _git(arguments: list[str], cwd: Path) -> None:
    environment = dict(os.environ)
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_NOSYSTEM": "1",
            "HOME": str(WORKSPACE),
        }
    )
    completed = subprocess.run(
        ["git", "-c", "user.email=studio@example.com", "-c", "user.name=Studio", *arguments],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"git {arguments[0]} failed: {completed.stderr}")


def make_repository(root: Path, name: str, files: dict[str, str | bytes]) -> Path:
    repository = root / name
    repository.mkdir(parents=True, exist_ok=True)
    _git(["init", "--quiet"], repository)
    for relative_path, content in files.items():
        target = repository / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8", newline="\n")
    _git(["add", "-A"], repository)
    _git(["commit", "--quiet", "-m", "fixture commit"], repository)
    return repository


MIT_LICENSE = (
    "MIT License\n\n"
    "Copyright (c) 2026 Fixture Owner\n\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy "
    "of this software and associated documentation files (the \"Software\"), to deal "
    "in the Software without restriction.\n"
)

GPL_LICENSE = (
    "GNU GENERAL PUBLIC LICENSE\n"
    "Version 3, 29 June 2007\n\n"
    "This program is free software: you can redistribute it and/or modify "
    "it under the terms of the GNU General Public License as published by "
    "the Free Software Foundation.\n"
)


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def fixture_repositories(client):
    from app.config import get_settings

    settings = get_settings()
    root = settings.local_import_root
    root.mkdir(parents=True, exist_ok=True)

    alpha_code = (
        "\"\"\"Arithmetic helpers used across the project.\"\"\"\n\n\n"
        "def add(left: int, right: int) -> int:\n"
        "    \"\"\"Return the sum of two integers.\"\"\"\n"
        "    return left + right\n\n\n"
        "def subtract(left: int, right: int) -> int:\n"
        "    \"\"\"Return the difference of two integers.\"\"\"\n"
        "    return left - right\n\n\n"
        "def multiply(left: int, right: int) -> int:\n"
        "    \"\"\"Return the product of two integers.\"\"\"\n"
        "    return left * right\n\n\n"
        "def divide(left: int, right: int) -> float:\n"
        "    \"\"\"Return the quotient of two integers.\"\"\"\n"
        "    if right == 0:\n"
        "        raise ValueError(\"right operand must not be zero\")\n"
        "    return left / right\n"
    )
    alpha_code_near_duplicate = alpha_code.replace("Arithmetic", "Arithmetic (copy)")
    alpha = make_repository(
        root,
        "alpha",
        {
            "LICENSE": MIT_LICENSE,
            "README.md": (
                "# Alpha\n\nSmall arithmetic library used as a studio fixture.\n\n"
                "Provides add, subtract, multiply, and divide helpers.\n"
            ),
            "src/calc.py": alpha_code,
            "src/calc_copy.py": alpha_code_near_duplicate,
            "tests/test_calc.py": (
                "from src.calc import add, divide\n\n\n"
                "def test_add():\n"
                "    assert add(2, 3) == 5\n\n\n"
                "def test_divide():\n"
                "    assert divide(6, 3) == 2.0\n"
            ),
            "package.json": (
                '{\n  "name": "alpha-fixture",\n  "version": "1.0.0",\n'
                '  "license": "MIT",\n  "main": "src/calc.py"\n}\n'
            ),
            "app.min.js": "var a=1,b=2;function f(){return a+b}f();",
            "package-lock.json": '{\n  "lockfileVersion": 3,\n  "packages": {}\n}\n',
            ".env": "ALPHA_TOKEN=xoctest1234567890abcdef\n",
            "assets/logo.png": b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00binary",
        },
    )

    beta = make_repository(
        root,
        "beta",
        {
            "LICENSE": GPL_LICENSE,
            "index.js": (
                "function greet(name) {\n"
                "  const message = `Hello, ${name}!`;\n"
                "  return message;\n"
                "}\n\n"
                "module.exports = { greet };\n"
            ),
            "src/math.js": (
                "function square(value) {\n"
                "  return value * value;\n"
                "}\n\n"
                "function cube(value) {\n"
                "  return value * value * value;\n"
                "}\n\n"
                "module.exports = { square, cube };\n"
            ),
        },
    )

    gamma = make_repository(
        root,
        "gamma",
        {
            "src/util.ts": (
                "export function identity<T>(value: T): T {\n"
                "  return value;\n"
                "}\n\n"
                "export function clamp(value: number, low: number, high: number): number {\n"
                "  return Math.max(low, Math.min(value, high));\n"
                "}\n"
            ),
            "src/calc.py": alpha_code,
            "NOTES.md": "# Gamma\n\nTypeScript utilities fixture without a licence file.\n",
        },
    )

    delta = make_repository(
        root,
        "delta",
        {
            "LICENSE": MIT_LICENSE,
            "config.py": (
                "\"\"\"Runtime configuration for the delta fixture.\"\"\"\n\n"
                "AWS_ACCESS_KEY_ID = \"AKIAIOSFODNN7EXAMPLE\"\n"
                "AWS_SECRET_ACCESS_KEY = \"wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY\"\n"
            ),
            "main.py": (
                "from config import AWS_ACCESS_KEY_ID\n\n\n"
                "def describe() -> str:\n"
                "    return \"delta\"\n"
            ),
        },
    )

    zeta_files: dict[str, str | bytes] = {"LICENSE": MIT_LICENSE}
    for module_index in range(8):
        lines = [f"\"\"\"Generated module {module_index} for the zeta fixture.\"\"\"\n\n"]
        for function_index in range(12):
            lines.extend(
                [
                    f"def task_{module_index}_{function_index}(value: int) -> int:\n"
                    f"    \"\"\"Task {module_index}-{function_index} helper.\"\"\"\n"
                    f"    result = value * {function_index + 1} + {module_index}\n"
                    "    return result\n\n",
                ]
            )
        zeta_files[f"pkg/module_{module_index}.py"] = "".join(lines)
    zeta = make_repository(root, "zeta", zeta_files)

    eta_files: dict[str, str | bytes] = {"LICENSE": MIT_LICENSE}
    for module_index in range(8):
        eta_files[f"pkg/small_{module_index}.py"] = (
            f"\"\"\"Small module {module_index} for the eta fixture.\"\"\"\n\n"
            f"def small_{module_index}a(value: int) -> int:\n"
            "    \"\"\"Helper a.\"\"\"\n"
            f"    return value + {module_index}\n\n"
            f"def small_{module_index}b(value: int) -> int:\n"
            "    \"\"\"Helper b.\"\"\"\n"
            f"    return value * {module_index + 1}\n"
        )
    eta = make_repository(root, "eta", eta_files)

    return {
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "delta": delta,
        "zeta": zeta,
        "eta": eta,
    }


def wait_for(predicate, timeout: float = 180.0, interval: float = 0.25, message: str = "condition"):
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            if predicate():
                return
        except Exception as exc:  # noqa: BLE001 - retry until deadline
            last_error = exc
        time.sleep(interval)
    raise AssertionError(f"Timed out waiting for {message}; last error: {last_error}")


def wait_for_job(client, job_id: str, timeout: float = 300.0) -> dict:
    def finished() -> bool:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] == "failed":
            raise AssertionError(f"job failed: {job.get('error')}")
        return job["status"] in {"completed", "cancelled", "interrupted"}

    wait_for(finished, timeout=timeout, message=f"job {job_id}")
    return client.get(f"/api/jobs/{job_id}").json()