"""Regression tests for the contamination screening.

The screen protects the project's only honest measurement instruments: the
frozen 39-task benchmark and the held-out suite. Two defects in the
original implementation silently let near-duplicates through while the
builder reported a clean corpus, and both are pinned down here.

* **Per-item overlap.** When every HumanEval prompt shared one label, a
  record that closely matched *one* of them had its overlap counted
  against the union of all 164, which pushed the estimate below the
  threshold. A record that reproduces one specific task must be caught.
* **The protected item is the denominator.** ``overlap / len(candidate)``
  scores near zero for a long record that embeds a whole benchmark task.
  The coverage of the protected item is the measure that answers the
  question the screen is asking.
"""

from __future__ import annotations

from src.training.data.contamination import ContaminationIndex, words


TASK_PROMPT = (
    "Write a function to compute the running total of a list of numbers "
    "and return the list of partial sums."
)

TASK_SOLUTION = """
def running_totals(numbers):
    totals = []
    total = 0
    for number in numbers:
        total += number
        totals.append(total)
    return totals
"""

OTHER_TASK = (
    "Write a function that checks whether a string is a valid palindrome "
    "ignoring case and non-alphanumeric characters."
)


def build_index() -> ContaminationIndex:
    index = ContaminationIndex()
    index.add("heldout:task-1", TASK_PROMPT)
    index.add("heldout:task-1", TASK_SOLUTION)
    index.add("heldout:task-2", OTHER_TASK)
    return index


def test_overlap_is_measured_per_protected_item():
    """A record that reproduces one task must be caught."""

    index = build_index()
    candidate = f"### Instruction:\n{TASK_PROMPT}\n### Response:\n{TASK_SOLUTION}"
    found = index.scan(candidate, threshold=0.35)
    assert "heldout:task-1" in found
    assert "heldout:task-2" not in found


def test_a_single_task_is_not_diluted_by_the_others():
    """The regression: one matching task among many must still trip.

    With a single label for the whole family the overlap of a record that
    matches exactly one task was divided by the number of *all* the
    family's shingles, which fell under the threshold.
    """

    index = ContaminationIndex()
    # Ten unrelated tasks share the family label.
    for number in range(10):
        index.add("family", f"Write a function that does something else entirely, task {number}.")
    index.add("heldout:only-match", TASK_PROMPT)
    index.add("heldout:only-match", TASK_SOLUTION)

    candidate = f"### Instruction:\n{TASK_PROMPT}\n### Response:\n{TASK_SOLUTION}"
    found = index.scan(candidate, threshold=0.35)
    assert "heldout:only-match" in found


def test_coverage_catches_a_task_embedded_in_a_long_record():
    """A long record that contains a whole task must be caught.

    With the candidate as the denominator, embedding a 60-shingle task in a
    4,000-shingle record scores 0.015 and passes.
    """

    index = build_index()
    padding = " ".join(f"filler{i} value{i} thing{i}" for i in range(900))
    candidate = f"{padding}\n{TASK_PROMPT}\n{TASK_SOLUTION}\n{padding}"
    found = index.scan(candidate, threshold=0.35)
    assert "heldout:task-1" in found
    assert found["heldout:task-1"]["coverage"] > 0.5


def test_unrelated_text_is_not_flagged():
    index = build_index()
    candidate = (
        "### Instruction:\nWrite a React component that renders a table of "
        "users with sortable columns and a search box.\n"
        "### Response:\n"
        "export function UserTable() { const [rows, setRows] = useState([]); "
        "return <table>{rows.map(r => <tr key={r.id}><td>{r.name}</td></tr>)}</table>; }"
    )
    assert index.scan(candidate, threshold=0.35) == {}


def test_matches_reports_both_measures():
    index = build_index()
    candidate = f"### Instruction:\n{TASK_PROMPT}\n### Response:\n{TASK_SOLUTION}"
    labels = index.matches(candidate, threshold=0.35)
    assert labels
    assert any(label.startswith("heldout:task-1:") for label in labels)


def test_short_text_has_no_shingles():
    index = build_index()
    assert index.scan("hi", threshold=0.35) == {}


def test_word_extraction_is_case_insensitive():
    assert words("Write A Function") == ["write", "a", "function"]


def test_add_accepts_a_list_of_strings():
    """The held-out suite stores ``tests`` as a list, not a string."""

    body = "\n".join(
        [
            "def compute_total(values):",
            "    total = 0",
            "    for value in values:",
            "        total += value",
            "    return total",
            "assert compute_total([1, 2, 3]) == 6",
        ]
    )
    index = ContaminationIndex()
    index.add("heldout:x", [body, "assert compute_total([]) == 0"])
    candidate = body + "\nassert compute_total([]) == 0"
    assert "heldout:x" in index.scan(candidate, threshold=0.35)


def test_the_builder_uses_the_shared_threshold():
    """The threshold must be defined in exactly one place.

    The builder once carried its own copy of the constant, which silently
    shadowed the shared value and made the corpus and the verifier
    disagree about what had been screened.
    """

    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))

    import build_multilang_corpus as builder

    from src.training.data.contamination import DEFAULT_THRESHOLD

    assert builder.CONTAMINATION_THRESHOLD == DEFAULT_THRESHOLD
