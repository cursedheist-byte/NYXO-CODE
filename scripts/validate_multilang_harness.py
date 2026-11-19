"""Validate the MultiPL-E execution harness with known-correct solutions.

An execution harness that rejects everything is worse than no harness: it
would report every model as scoring zero. This script feeds hand-written
correct implementations of a MultiPL-E problem through the exact same
normalisation and execution path used by ``scripts/evaluate_multilingual.py``
and asserts that they pass.

It also covers the two completion shapes a model realistically produces, so
that the brace-repair logic is proven rather than assumed:

* **canonical** - the body only, matching the MultiPL-E prompt convention.
* **echoed** - the model repeats the opening brace that the prompt already
  provides, and closes the function itself.

Run with::

    .venv/Scripts/python.exe scripts/validate_multilang_harness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_multilingual import (  # noqa: E402
    execute_tasks,
    load_tasks,
    normalize_completion,
    syntax_ok,
)

WORKSPACE = ROOT / "studio/workspace/multilingual_eval/validation"

# The function body of HumanEval_0 (has_close_elements), correct in both
# languages. This is the "canonical" shape: no duplicated opening brace.
JS_BODY = """  for (let i = 0; i < numbers.length; i++) {
    for (let j = i + 1; j < numbers.length; j++) {
      if (Math.abs(numbers[i] - numbers[j]) < threshold) {
        return true;
      }
    }
  }
  return false;
"""

CPP_BODY = """  for (size_t i = 0; i < numbers.size(); i++) {
    for (size_t j = i + 1; j < numbers.size(); j++) {
      if (fabs(numbers[i] - numbers[j]) < threshold) {
        return true;
      }
    }
  }
  return false;
"""

# The "echoed" shape: the model repeats the opening brace from the prompt and
# closes the function itself.
JS_ECHOED = "{\n" + JS_BODY + "}\n"
CPP_ECHOED = "{\n" + CPP_BODY + "}\n"


def main() -> int:
    failures: list[str] = []

    cases = (
        ("js", "canonical", JS_BODY),
        ("js", "echoed", JS_ECHOED),
        ("cpp", "canonical", CPP_BODY),
        ("cpp", "echoed", CPP_ECHOED),
    )

    for language, shape, raw in cases:
        tasks = load_tasks(language, "humaneval")
        if not tasks:
            print(f"{language}: dataset missing")
            failures.append(f"{language}: no dataset")
            continue
        task = next((t for t in tasks if t["name"].endswith("_0_has_close_elements")), tasks[0])
        tests = task.get("tests") or ""
        body, repaired = normalize_completion(task["prompt"], raw, tests, language)
        program = task["prompt"] + body + tests
        parsed = syntax_ok(program, language)
        if not parsed:
            failures.append(f"{language}/{shape}: assembled program does not parse")
            print(f"{language}/{shape}: syntax_valid=False")
            continue
        record = {
            "name": task["name"],
            "language": language,
            "prompt": task["prompt"],
            "tests": tests,
            "completion": body,
            "syntax_valid": True,
            "non_empty": True,
        }
        results = execute_tasks([record], language, "humaneval", WORKSPACE / f"{language}_{shape}")
        passed = bool(results[0].get("passed"))
        stage = results[0].get("stage")
        output = (results[0].get("output") or "")[:300]
        print(f"{language}/{shape}: repaired={repaired} passed={passed} stage={stage}")
        if not passed:
            print(f"  output: {output}")
            failures.append(f"{language}/{shape}: reference solution did not pass")
        else:
            print(f"  harness validated for {language} ({task['name']}, {shape})")

    if failures:
        print("\nHARNESS VALIDATION FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nHarness validated: reference solutions pass in every executable language.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
