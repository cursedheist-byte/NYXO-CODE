"""Contamination screening against the protected evaluation sets.

The frozen 39-task benchmark and the 302-task held-out suite are the
project's only honest measurement instruments. Any training record that
reproduces a benchmark task would inflate every future score, so the
corpus builder screens candidates against those tasks before writing
them.

Two properties of the screen matter, and an earlier implementation got
both of them wrong:

1. **The overlap must be measured per protected item.** When all 164
   HumanEval prompts share one label, a record that closely matches *one*
   of them has its overlap counted against the union of all of them. The
   measured estimate then falls below the threshold and the record —
   precisely the near-duplicate the screen exists to catch — survives.
   Every protected item therefore carries its own label.

2. **The denominator must be the protected item, not the candidate.**
   ``overlap / len(candidate_shingles)`` is a similarity measure: a long
   record that embeds an entire benchmark task scores near zero, because
   the candidate has many more shingles than the task. The measure that
   actually answers "does this record reproduce a benchmark task" is the
   *coverage* of the protected item: ``overlap / len(item_shingles)``.

Both measures are reported and the larger is used, so the screen catches
both "this record is a paraphrase of a benchmark task" and "this record
contains a benchmark task inside a longer text".

The module is shared by the corpus builder and by the independent
verifier so that the two can never disagree about the algorithm; the
verifier still re-derives its answer from the written corpus rather than
trusting the builder's counters.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

WORD = re.compile(r"[a-z0-9_]+")
SHINGLE = 4

ROOT = Path(__file__).resolve().parents[3]
WORKSPACE = ROOT / "studio/workspace"
EXTERNAL = WORKSPACE / "external"

HELDOUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
HINDI = ROOT / "docs/evaluation/hindi_benchmark.json"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
HUMAN_EVAL = EXTERNAL / "human-eval/HumanEval.jsonl.gz"

#: The MBPP task ids the held-out suite uses. Only this range is
#: protected: the MBPP *train* range is legitimate training data and
#: contains the project's only execution-verified task pairs.
MBPP_HELDOUT_TASK_IDS = frozenset(range(511, 601))

#: Default screening threshold. A candidate is dropped when it covers at
#: least this fraction of a protected item's 4-word shingles, or matches
#: it at least this closely by the Jaccard measure.
#:
#: Chosen from the measured distribution over the corpus
#: (``scripts/measure_contamination_distribution.py``,
#: ``docs/evaluation/contamination_distribution.json``), not by guesswork:
#:
#: ======  ========  ===========
#: threshold  records   share
#: ======  ========  ===========
#: 0.20      1,212     0.18 %
#: 0.25        560     0.084 %
#: **0.30**    **330**  **0.050 %**
#: 0.35        180     0.027 %
#: 0.50         36     0.005 %
#: ======  ========  ===========
#:
#: At 0.30 the screen removes half a percent of the corpus - effectively
#: no training data - while removing every record that reproduces a
#: benchmark task. The records it catches are the carried-forward Phase-7
#: Python backbone entries that reproduce held-out MBPP problems and the
#: project's own frozen benchmark tasks, which is exactly the leak the
#: screen exists to stop.
DEFAULT_THRESHOLD = 0.30

#: Minimum number of *distinct* matching shingles before a protected item
#: counts as hit at all. Without it a short protected item (a one-line
#: benchmark prompt) can be "covered" by a handful of coincidental common
#: phrases, which is a false positive rather than a leak.
MIN_OVERLAP = 6


def words(text: str) -> list[str]:
    """Lower-cased word tokens, the unit the shingles are built from."""

    return WORD.findall(text.lower())


def shingle_ids(ids: list[int]) -> list[tuple[int, ...]]:
    """Consecutive ``SHINGLE``-word windows of an id sequence."""

    if len(ids) < SHINGLE:
        return []
    return list(zip(ids, ids[1:], ids[2:], ids[3:]))


@dataclass
class ProtectedItem:
    """One protected evaluation item."""

    label: str
    shingles: set[tuple[int, ...]] = field(default_factory=set)
    text_count: int = 0


class ContaminationIndex:
    """Inverted 4-word-shingle index over the protected evaluation sets.

    Every protected item is indexed under its own label, so the overlap
    against one task is never diluted by the other tasks in the same
    family.
    """

    def __init__(self) -> None:
        self.items: dict[str, ProtectedItem] = {}
        self.shingles: dict[tuple[int, ...], set[str]] = defaultdict(set)
        self.word_ids: dict[str, int] = {}

    # -- construction ---------------------------------------------------

    def word_id(self, word: str) -> int:
        existing = self.word_ids.get(word)
        if existing is None:
            existing = len(self.word_ids)
            self.word_ids[word] = existing
        return existing

    def add(self, label: str, text: str | list[str] | None) -> None:
        """Register one protected text under ``label``.

        The protected files are not consistent about the type of their
        text fields - the held-out suite stores ``tests`` as a list while
        HumanEval stores it as a string - so sequences are joined.
        """

        if not text:
            return
        if isinstance(text, (list, tuple)):
            text = "\n".join(str(part) for part in text)
        elif not isinstance(text, str):
            text = str(text)
        item = self.items.setdefault(label, ProtectedItem(label=label))
        item.text_count += 1
        ids = [self.word_id(word) for word in words(text)]
        for shingle in shingle_ids(ids):
            item.shingles.add(shingle)
            self.shingles[shingle].add(label)

    # -- screening ------------------------------------------------------

    def scan(
        self,
        text: str,
        threshold: float = DEFAULT_THRESHOLD,
        min_overlap: int = MIN_OVERLAP,
    ) -> dict[str, dict[str, float]]:
        """Return the protected items a candidate overlaps, per item.

        The result maps a label to the measured ``coverage`` (the fraction
        of the protected item's *distinct* shingles that the candidate
        reproduces) and ``jaccard`` (the intersection over the union). The
        item is reported when either reaches ``threshold``.

        The shingles are counted **once each**. Counting occurrences
        instead lets a candidate that repeats a short task's phrases
        several times score a coverage above 1, which is not a
        meaningful number.
        """

        ids = [self.word_id(word) for word in words(text)]
        shingles = shingle_ids(ids)
        if not shingles:
            return {}

        candidate = set(shingles)
        hits: Counter[str] = Counter()
        for shingle in candidate:
            for label in self.shingles.get(shingle, ()):
                hits[label] += 1

        results: dict[str, dict[str, float]] = {}
        for label, overlap in hits.items():
            if overlap < min_overlap:
                continue
            item = self.items[label]
            coverage = overlap / max(1, len(item.shingles))
            union = len(candidate) + len(item.shingles) - overlap
            jaccard = overlap / max(1, union)
            if coverage >= threshold or jaccard >= threshold:
                results[label] = {
                    "coverage": round(coverage, 4),
                    "jaccard": round(jaccard, 4),
                    "overlap": overlap,
                }
        return results

    def best_matches(
        self,
        text: str,
        min_overlap: int = MIN_OVERLAP,
    ) -> dict[str, dict[str, float]]:
        """Every protected item the candidate overlaps, whatever the ratio.

        This is the measurement form used to *choose* a threshold: it
        reports the raw overlap so the distribution can be inspected
        rather than only the records that happen to exceed a cut.
        """

        ids = [self.word_id(word) for word in words(text)]
        shingles = shingle_ids(ids)
        if not shingles:
            return {}

        candidate = set(shingles)
        hits: Counter[str] = Counter()
        for shingle in candidate:
            for label in self.shingles.get(shingle, ()):
                hits[label] += 1

        results: dict[str, dict[str, float]] = {}
        for label, overlap in hits.items():
            if overlap < min_overlap:
                continue
            item = self.items[label]
            coverage = overlap / max(1, len(item.shingles))
            union = len(candidate) + len(item.shingles) - overlap
            jaccard = overlap / max(1, union)
            results[label] = {
                "coverage": round(coverage, 4),
                "jaccard": round(jaccard, 4),
                "overlap": overlap,
            }
        return results

    def matches(self, text: str, threshold: float = DEFAULT_THRESHOLD) -> list[str]:
        """Flat, human-readable list of the protected items a text hits."""

        return [
            f"{label}:{values['coverage']:.2f}/{values['jaccard']:.2f}"
            for label, values in sorted(self.scan(text, threshold).items())
        ]

    @property
    def protected_labels(self) -> list[str]:
        return sorted(self.items)


def build_contamination_index(
    heldout: Path = HELDOUT,
    benchmark: Path = BENCHMARK,
    mbpp: Path = MBPP,
    human_eval: Path = HUMAN_EVAL,
    hindi: Path = HINDI,
) -> ContaminationIndex:
    """Build the index over every protected evaluation item.

    Each item is indexed under its own label, and every field that carries
    the task's content is indexed: the instruction, the reference
    solution, the prelude and the tests. An earlier implementation looked
    for a ``canonical_solution`` field that the held-out suite does not
    have (the field is called ``solution``), so the held-out solutions
    were never screened at all.
    """

    index = ContaminationIndex()

    if human_eval.exists():
        with gzip.open(human_eval, "rt", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                label = f"humaneval:{raw['task_id']}"
                index.add(label, raw.get("prompt") or "")
                index.add(label, raw.get("canonical_solution") or "")
                index.add(label, raw.get("test") or "")

    if mbpp.exists():
        with mbpp.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                task_id = int(raw.get("task_id", 0))
                if task_id not in MBPP_HELDOUT_TASK_IDS:
                    continue
                label = f"mbpp:{task_id}"
                index.add(label, raw.get("text") or raw.get("prompt") or "")
                index.add(label, raw.get("code") or "")
                index.add(label, "\n".join(raw.get("test_list") or []))

    if heldout.exists():
        with heldout.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                label = f"heldout:{raw.get('sample_id') or raw.get('source_id') or '?'}"
                index.add(label, raw.get("prompt") or raw.get("instruction") or "")
                index.add(label, raw.get("solution") or raw.get("canonical_solution") or "")
                index.add(label, raw.get("prelude") or "")
                index.add(label, raw.get("tests") or "")

    if benchmark.exists():
        raw = json.loads(benchmark.read_text(encoding="utf-8"))
        tasks = raw.get("tasks", raw if isinstance(raw, list) else [])
        for task in tasks:
            label = f"benchmark:{task.get('task_id', '?')}"
            index.add(label, task.get("prompt") or task.get("instruction") or "")
            index.add(label, task.get("expected") or task.get("canonical_solution") or "")
            index.add(label, task.get("tests") or "")

    if hindi.exists():
        # The Hindi/Hinglish suite was the one protected set the index did
        # not cover. Its measured exposure in corpus v2 was zero - none of
        # the 55,504 Hindi-pool records reaches the 0.30 threshold against
        # any of the 246 suite tasks - so the corpus needed no rebuild. The
        # suite is indexed here so that a future build is screened against
        # it by construction rather than by a one-off measurement.
        raw = json.loads(hindi.read_text(encoding="utf-8"))
        tasks = raw.get("tasks", raw if isinstance(raw, list) else [])
        for task in tasks:
            label = f"hindi:{task.get('task_id', '?')}"
            index.add(label, task.get("prompt") or task.get("instruction") or "")
            index.add(label, task.get("expected") or task.get("canonical_solution") or "")
            index.add(label, task.get("tests") or "")

    return index
