"""Authored Python curriculum items for the NYXO-CODE Python-first program.

Every item is written for this project. No item is copied from a repository or
another dataset. `code`, `tests` and fixed code in debug items are syntax-checked
with `ast.parse` during dataset build; because no isolated sandbox is installed,
generated code is never executed. Functional testing is therefore reported as
unavailable rather than as a pass.

Item fields
-----------
level       : 1-6 curriculum level
category    : capability category (aligned with the Python benchmark where possible)
kind        : exercise | explain | debug | test | project
instruction : natural-language instruction (English unless language="hi")
language    : "en" or "hi"
code        : response code (required for exercise/debug/test/project)
input       : optional code shown as context in the prompt
explanation : optional prose appended to the response, or the whole response for
              kind="explain"
buggy       : original incorrect code for kind="debug"
error       : observed error or symptom for kind="debug"
"""

from __future__ import annotations


def item(
    level: int,
    category: str,
    kind: str,
    instruction: str,
    *,
    code: str = "",
    input: str = "",
    explanation: str = "",
    buggy: str = "",
    error: str = "",
    language: str = "en",
) -> dict:
    return {
        "level": level,
        "category": category,
        "kind": kind,
        "instruction": instruction,
        "language": language,
        "code": code.strip("\n"),
        "input": input.strip("\n"),
        "explanation": explanation.strip(),
        "buggy": buggy.strip("\n"),
        "error": error.strip(),
    }


from . import l1, l2, l3, l4, l5, l6, explanations, projects  # noqa: E402

ITEMS: list[dict] = [
    *l1.ITEMS,
    *l2.ITEMS,
    *l3.ITEMS,
    *l4.ITEMS,
    *l5.ITEMS,
    *l6.ITEMS,
    *explanations.ITEMS,
    *projects.ITEMS,
]

__all__ = ["ITEMS", "item"]
