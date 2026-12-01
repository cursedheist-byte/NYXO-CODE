"""Tests for the per-register Hindi/Hinglish analysis instrument.

The Hindi suite exists to answer one question the functional score cannot:
does the model answer in the register it was asked in? The instrument that
answers it has to be right about three things before it is allowed to judge a
model:

* the **Devanagari share** of a completion has to be one for text that is
  Devanagari and zero for text that is not - otherwise the metric cannot
  distinguish "answered in Hindi" from "answered in English";
* the **identifier** metric has to recognise a definition in every language
  the suite uses, and has to report "not applicable" - not "failed" - for a
  language with no named functions at all;
* the instrument has to score the **authored reference solutions** as
  correctly obeying their prompts. A metric that says a known-good answer
  does not honour the instruction is broken, and must not be used to report
  that a model does not.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyse_hindi_registers import (  # noqa: E402
    DEFINITION_PATTERNS,
    analyse,
    devanagari_share,
)

from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER = ROOT / "configs" / "tokenizer" / "phase9_byte_level_bpe_32k_v3"
HINDI_SUITE = ROOT / "docs" / "evaluation" / "hindi_benchmark.json"


@pytest.fixture(scope="module")
def tokenizer() -> NyxoTokenizer:
    return NyxoTokenizer.from_pretrained(TOKENIZER)


def test_devanagari_share_is_one_for_devanagari_text(tokenizer: NyxoTokenizer) -> None:
    hits, total = devanagari_share("एक फंक्शन लिखो जो स्वरों की संख्या लौटाए", tokenizer)
    assert total > 0
    assert hits == total


def test_devanagari_share_is_zero_for_english_text(tokenizer: NyxoTokenizer) -> None:
    hits, total = devanagari_share("def count_vowels(text):\n    return 0", tokenizer)
    assert total > 0
    assert hits == 0


def test_devanagari_share_is_partial_for_mixed_text(tokenizer: NyxoTokenizer) -> None:
    hits, total = devanagari_share("नमस्ते def count_vowels(text): return 0", tokenizer)
    assert 0 < hits < total


def test_every_suite_language_has_a_definition_rule_or_is_excluded() -> None:
    suite = json.loads(HINDI_SUITE.read_text(encoding="utf-8"))
    languages = {task["language"] for task in suite["tasks"]}
    # The languages with no named-function concept are deliberately absent
    # from the pattern table: sql, html and css score "not applicable".
    for language in ("sql", "html", "css"):
        assert language not in DEFINITION_PATTERNS
    assert languages - set(DEFINITION_PATTERNS) == {"sql", "html", "css"}


def test_reference_solutions_honour_their_entry_point(tokenizer: NyxoTokenizer) -> None:
    """The instrument must score the authored solutions as obeying.

    Every authored reference solution defines the function its prompt names,
    in the language of the task. If the identifier metric did not recognise
    that, it could not be used to say a model failed to obey.
    """

    from src.training.data.hindi_corpus import TASKS, evaluation_tasks

    solutions = {task.id: task.solution for task in TASKS}
    suite = json.loads(HINDI_SUITE.read_text(encoding="utf-8"))
    tasks = {task["task_id"]: task for task in suite["tasks"]}

    records = []
    for task in evaluation_tasks():
        source = task["source_task_id"]
        records.append(
            {
                "task_id": task["task_id"],
                "completion": solutions[source],
                "code": solutions[source],
                "syntax_valid": True,
                "non_empty": True,
                "generated_tokens": 10,
                "repeated_line_rate": 0.0,
            }
        )

    report = analyse(
        {"suite": "hindi", "checkpoints": [{"path": "reference", "records": records}]},
        tokenizer,
        tasks,
    )

    by_register = report["by_register"]
    assert set(by_register) == {"en", "hi", "hinglish"}
    for register, stats in by_register.items():
        assert stats["tasks"] == 82, register
        # The authored solutions write their **comments** in Hindi in every
        # register - the code is English, the prose around it is Devanagari.
        # That is what the corpus teaches, and it is why the Devanagari share
        # of a correct answer is well above zero even in the English register.
        assert stats["devanagari_token_share"] > 0.0, register
        assert stats["devanagari_token_share"] < 1.0, register
        assert stats["identifier_honour_rate"] == 1.0, register
        # Five tasks per register state no identifier: two SQL, one bash,
        # one HTML and one CSS. They are excluded from the denominator
        # rather than counted as failures - a task that names nothing cannot
        # be failed for not reproducing a name.
        assert stats["identifier_not_applicable"] == 5, register
        assert stats["identifier_applicable"] == 77, register


def test_identifier_metric_rejects_a_wrong_name(tokenizer: NyxoTokenizer) -> None:
    suite = json.loads(HINDI_SUITE.read_text(encoding="utf-8"))
    tasks = {task["task_id"]: task for task in suite["tasks"]}
    task_id = next(tid for tid, task in tasks.items() if task["language"] == "python")
    entry_point = tasks[task_id]["entry_point"]

    wrong = {
        "suite": "hindi",
        "checkpoints": [
            {
                "path": "synthetic",
                "records": [
                    {
                        "task_id": task_id,
                        "completion": "def something_else(value):\n    return value",
                        "code": "def something_else(value):\n    return value",
                        "syntax_valid": True,
                        "non_empty": True,
                        "generated_tokens": 8,
                        "repeated_line_rate": 0.0,
                    }
                ],
            }
        ],
    }
    report = analyse(wrong, tokenizer, tasks)
    entry = next(e for e in report["entries"] if e["task_id"] == task_id)
    assert entry["defines_entry_point"] is False
    assert entry_point and entry_point not in "something_else"
