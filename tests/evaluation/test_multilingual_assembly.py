"""Regression tests for the MultiPL-E program assembly logic.

The multi-language harness assembles every candidate program as::

    prompt + completion + tests

MultiPL-E prompts always end with an *open* function signature, and the
test block is appended verbatim, so the two halves have to be reconciled
before a program can be parsed or executed. These tests pin down that
reconciliation: a regression here silently turns every language score
into zero.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_multilingual import (  # noqa: E402
    brace_delta,
    normalize_completion,
    syntax_ok,
    closing_brace_comes_from_tests,
)

# A minimal prompt in the MultiPL-E shape: the signature is open.
JS_PROMPT = "// comment with a brace { in it\nfunction f(a){\n"
JS_TESTS = "const assert = require('node:assert');\n\nfunction test() {\n  assert.ok(f(1));\n}\n\ntest();\n"

CPP_PROMPT = "#include<bits/stdc++.h>\nbool f(int a) {\n"
CPP_TESTS = "}\nint main() {\n    return f(1) ? 0 : 1;\n}\n"

JS_BODY = "  if (a > 0) {\n    return true;\n  }\n  return false;\n"
CPP_BODY = "  if (a > 0) {\n    return true;\n  }\n  return false;\n"


def test_brace_delta_ignores_strings_and_comments():
    source = 'const s = "}{";\n// {\n/* } */\nfunction f() {\n'
    assert brace_delta(source, "js") == 1


def test_brace_delta_counts_real_braces():
    assert brace_delta("{ a { b } }", "js") == 0
    assert brace_delta("{ a { b }", "js") == 1
    assert brace_delta("}", "js") == -1


def test_closing_brace_comes_from_tests_detects_both_conventions():
    assert closing_brace_comes_from_tests(CPP_TESTS) is True
    assert closing_brace_comes_from_tests(JS_TESTS) is False


@pytest.mark.parametrize(
    ("language", "prompt", "tests", "body"),
    [
        ("js", JS_PROMPT, JS_TESTS, JS_BODY),
        ("cpp", CPP_PROMPT, CPP_TESTS, CPP_BODY),
    ],
)
def test_canonical_completion_assembles_into_a_parsable_program(language, prompt, tests, body):
    """The bare body must be completed to the language's convention."""

    completion, _ = normalize_completion(prompt, body, tests, language)
    program = prompt + completion + tests
    assert brace_delta(program, language) == 0
    assert syntax_ok(program, language), program


def test_javascript_completion_gains_a_closing_brace():
    """js test blocks do not close the function, so the completion must."""

    completion, repaired = normalize_completion(JS_PROMPT, JS_BODY, JS_TESTS, "js")
    assert repaired is True
    assert completion.rstrip().endswith("}")
    assert syntax_ok(JS_PROMPT + completion + JS_TESTS, "js")


def test_cpp_completion_is_left_alone():
    """cpp test blocks close the function, so the body must stay bare."""

    completion, repaired = normalize_completion(CPP_PROMPT, CPP_BODY, CPP_TESTS, "cpp")
    assert repaired is False
    assert completion == CPP_BODY
    assert syntax_ok(CPP_PROMPT + completion + CPP_TESTS, "cpp")


@pytest.mark.parametrize(
    ("language", "prompt", "tests", "body"),
    [
        ("js", JS_PROMPT, JS_TESTS, JS_BODY),
        ("cpp", CPP_PROMPT, CPP_TESTS, CPP_BODY),
    ],
)
def test_echoed_opening_brace_still_assembles(language, prompt, tests, body):
    """A model that repeats the prompt's opening brace must still work."""

    echoed = "{\n" + body + "}\n"
    completion, _ = normalize_completion(prompt, echoed, tests, language)
    program = prompt + completion + tests
    assert brace_delta(program, language) == 0
    assert syntax_ok(program, language), program


def test_unparsable_completion_is_not_repaired_into_validity():
    """The normaliser must not invent a passing program from broken code."""

    broken = "  if (a > ) { true; }\n"
    completion, _ = normalize_completion(CPP_PROMPT, broken, CPP_TESTS, "cpp")
    assert not syntax_ok(CPP_PROMPT + completion + CPP_TESTS, "cpp")
