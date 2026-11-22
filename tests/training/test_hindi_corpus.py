"""Tests for the authored Hindi/Hinglish task bank.

The bank is the only Hindi and Hinglish signal the project has: the
measured corpus contained exactly one Devanagari record out of 663,949.
Three properties have to hold, or the data is worthless:

* every task is actually **correct** - the reference solution must pass its
  own assertions, otherwise the evaluation suite measures the wrong thing;
* every task is really available in all three registers, otherwise the
  English control column of the suite is not a control;
* the Hindi text is genuinely Hindi and the Hinglish text is genuinely
  romanised Hindi, otherwise the labels are a lie and the measurement
  means nothing.
"""

from __future__ import annotations

import re

import pytest

from src.training.data.hindi_corpus import (
    EVALUATION_REGISTERS,
    INSTRUCTION_TEMPLATE,
    TASKS,
    TRAINING_REGISTERS,
    evaluation_tasks,
    evaluation_tests,
    iter_training_records,
    statistics,
)

DEVANAGARI = re.compile(r"[\u0900-\u097F]")

#: A Hinglish instruction is Hindi written in Latin script. These markers are
#: the verbs that recur across the bank; a register that has none of them
#: is not Hinglish.
HINGLISH_MARKERS = (
    "likho",
    "likh",
    "banao",
    "bana",
    "karo",
    "kare",
    "de ",
    "dena",
    "chahiye",
    "wahi",
)


def test_the_bank_is_not_empty():
    assert len(TASKS) >= 40


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_every_task_has_all_three_registers(task):
    registers = [name for name, _ in task.instructions]
    for required in ("en", "hi", "hinglish"):
        assert required in registers, f"{task.id} is missing the {required} register"
    # Two Hindi and two Hinglish phrasings, so the model learns the
    # register rather than one fixed sentence.
    assert registers.count("hi") >= 2, f"{task.id} needs two Hindi phrasings"
    assert registers.count("hinglish") >= 2, f"{task.id} needs two Hinglish phrasings"


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_the_hindi_text_is_devanagari(task):
    assert DEVANAGARI.search(task.instruction("hi")), (
        f"{task.id} has no Devanagari in its Hindi text"
    )


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_the_hinglish_text_is_romanised_hindi(task):
    text = task.instruction("hinglish")
    assert not DEVANAGARI.search(text), f"{task.id} writes Hinglish in Devanagari"
    assert any(marker in text.lower() for marker in HINGLISH_MARKERS), (
        f"{task.id} does not look like Hinglish: {text!r}"
    )


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_the_english_text_is_latin_and_carries_no_devanagari(task):
    text = task.instruction("en")
    assert not DEVANAGARI.search(text)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_the_reference_solution_passes_its_own_assertions(task):
    if task.language != "python":
        pytest.skip("only Python tasks are executed")
    namespace: dict = {}
    exec(compile(task.solution, f"<{task.id}>", "exec"), namespace)
    for assertion in task.tests:
        exec(compile(assertion, f"<{task.id}-test>", "exec"), namespace)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.id)
def test_the_solution_has_a_hindi_docstring(task):
    assert DEVANAGARI.search(task.solution), (
        f"{task.id} has no Hindi in its solution, so the model is never taught "
        "to write Hindi-commented code"
    )


def test_the_training_records_use_the_corpus_template():
    records = list(iter_training_records())
    assert len(records) == len(TASKS) * len(TRAINING_REGISTERS)
    for record in records:
        assert record["prompt"].startswith("### Instruction:\n")
        assert record["prompt"].endswith("### Input:\n### Response:\n")
        assert record["response"].strip()
        assert record["origin"] == "authored"
        assert record["provenance"]["register"] in TRAINING_REGISTERS


def test_the_evaluation_suite_has_one_task_per_task_and_register():
    tasks = evaluation_tasks()
    assert len(tasks) == len(TASKS) * len(EVALUATION_REGISTERS)
    identifiers = [task["task_id"] for task in tasks]
    assert len(set(identifiers)) == len(identifiers)


def test_the_evaluation_suite_keeps_the_same_task_across_registers():
    """The English column is only a control if the task does not change."""

    by_source: dict[str, set[str]] = {}
    for task in evaluation_tasks():
        by_source.setdefault(task["source_task_id"], set()).add(task["register"])
    for source, registers in by_source.items():
        assert registers == set(EVALUATION_REGISTERS), f"{source} is missing a register"


def test_the_test_plan_covers_exactly_the_executable_tasks():
    plans = evaluation_tests()
    python_tasks = [task for task in TASKS if task.language == "python"]
    assert len(plans) == len(python_tasks) * len(EVALUATION_REGISTERS)
    for task_id, plan in plans.items():
        assert plan["test"].strip(), f"{task_id} has an empty test"


def test_the_statistics_are_measured_not_asserted():
    stats = statistics()
    assert stats["tasks"] == len(TASKS)
    assert stats["evaluation_tasks"] == len(evaluation_tasks())
    assert stats["executable_tasks"] == sum(
        1 for task in TASKS if task.language == "python"
    )
