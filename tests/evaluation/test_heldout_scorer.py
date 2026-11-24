"""Regression tests for the held-out functional scorer.

The held-out split is the project's primary comparison instrument: it was
never trained on, and the Phase-7 cycle-15 result on it (13/302 strict,
14/302 name-agnostic) is the number every later model has to beat. The
scorer therefore has to reproduce the Phase-7 protocol exactly, or the
comparison is meaningless.

Two things can silently break it:

* the **assembly** of a task - a human-eval row continues its raw-code
  prompt, an mbpp/authored row does not - and
* the **alias rule**, which is what makes the name-agnostic score
  different from the strict one.

These tests pin down both, and they pin the size of the split itself, so
a truncated or reshuffled suite cannot quietly change the denominator.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_heldout_functional import (  # noqa: E402
    DEFAULT_TASKS,
    alias_plan_for,
    assemble_solution,
)

HELD_OUT = DEFAULT_TASKS


def _rows() -> list[dict]:
    return [
        json.loads(line)
        for line in HELD_OUT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ----------------------------------------------------------------------
# the split itself
# ----------------------------------------------------------------------


def test_visible_split_is_the_302_rows_the_phase7_number_was_measured_on():
    """The denominator of the headline comparison is pinned here."""

    rows = _rows()
    visible = [row for row in rows if row.get("visibility") == "visible"]
    assert len(visible) == 302, f"visible rows changed: {len(visible)}"


def test_every_row_carries_the_fields_the_scorer_needs():
    rows = _rows()
    for row in rows:
        assert row.get("sample_id")
        assert row.get("dataset")
        assert "prompt" in row
        assert "tests" in row and row["tests"]


def test_the_three_datasets_are_all_present():
    counts = Counter(row["dataset"] for row in _rows() if row.get("visibility") == "visible")
    assert counts["authored"] == 48
    assert counts["human-eval"] == 164
    assert counts["mbpp"] == 90
    assert sum(counts.values()) == 302


# ----------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------


def test_human_eval_continues_its_raw_code_prompt():
    """A human-eval prompt is code, so the completion continues it."""

    row = {"dataset": "human-eval", "prompt": "def f(x):\n    ", "tests": []}
    completion = "return x + 1\n"
    assert assemble_solution(row, completion) == "def f(x):\n    return x + 1\n"


@pytest.mark.parametrize("dataset", ["mbpp", "authored"])
def test_template_rows_score_the_completion_alone(dataset):
    """mbpp and authored rows carry the instruction template, not code."""

    row = {"dataset": dataset, "prompt": "### Instruction:\nadd two numbers\n", "tests": []}
    completion = "```python\ndef add(a, b):\n    return a + b\n```\n"
    solution = assemble_solution(row, completion)
    assert solution.startswith("def add(a, b):")
    assert "```" not in solution
    assert "### Instruction:" not in solution


def test_assembly_is_not_the_same_for_the_two_shapes():
    """A regression that unified the two shapes would change every score."""

    human = {"dataset": "human-eval", "prompt": "def f(x):\n    ", "tests": []}
    template = {"dataset": "mbpp", "prompt": "### Instruction:\n", "tests": []}
    completion = "return 1\n"
    assert assemble_solution(human, completion) != assemble_solution(template, completion)


# ----------------------------------------------------------------------
# the alias rule
# ----------------------------------------------------------------------


def test_alias_rule_binds_a_differently_named_mbpp_function():
    """The MBPP prompt hides the name, so the alias rule is the whole point."""

    tests = ["assert candidate([1, 2, 3]) == 6"]
    solution = "def total(values):\n    return sum(values)\n"
    alias = alias_plan_for({"dataset": "mbpp", "tests": tests}, solution)
    assert alias is not None
    expected, defined, aliased = alias
    assert expected == "candidate"
    assert defined == "total"
    assert "candidate" in aliased
    assert "def total(" in aliased


def test_alias_rule_is_not_applied_to_non_mbpp_rows():
    """HumanEval prompts do state the name, so aliasing there would be wrong."""

    tests = ["assert candidate([1, 2, 3]) == 6"]
    solution = "def total(values):\n    return sum(values)\n"
    assert alias_plan_for({"dataset": "human-eval", "tests": tests}, solution) is None
    assert alias_plan_for({"dataset": "authored", "tests": tests}, solution) is None


def test_alias_rule_refuses_a_solution_that_does_not_parse():
    """A broken solution must not be aliased into looking well formed."""

    tests = ["assert candidate([1, 2, 3]) == 6"]
    assert alias_plan_for({"dataset": "mbpp", "tests": tests}, "def total(:\n") is None


def test_alias_rule_refuses_a_solution_with_several_functions():
    """Exactly one top-level function may be bound; more is ambiguous."""

    tests = ["assert candidate([1, 2, 3]) == 6"]
    solution = "def total(values):\n    return sum(values)\n\n\ndef other():\n    return 1\n"
    assert alias_plan_for({"dataset": "mbpp", "tests": tests}, solution) is None
