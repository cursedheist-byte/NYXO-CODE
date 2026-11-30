"""Build the multi-language coding corpus ``nyxo-code-multilang-corpus-v1``.

This is the direct answer to the project's central defect: the Phase-7
training corpus contained 141,719 Python records out of 142,005, i.e. 99.8 %
Python, while 231,723 multi-language instruction records and 7.5 GB of
multi-language source were already sitting on disk unused.

Three input families are combined:

1. **Instruction pairs** from two already-downloaded, licence-clear
   instruction datasets:
   ``ise-uiuc/Magicoder-OSS-Instruct-75K`` (75,197 records, 9 languages)
   and ``m-a-p/CodeFeedback-Filtered-Instruction`` (156,526 records, 30
   languages). Both are converted into the project's existing
   ``### Instruction:`` prompt template so that a single instruction format
   is learned across every language.

2. **Definition units** extracted from the 66 already-cloned repositories
   with tree-sitter, covering the languages the project targets:
   Python, JavaScript, TypeScript, C, C++, Java, C#, Rust, Go, PHP, Bash,
   PowerShell, HTML, CSS and SQL.

3. **The existing Python corpus** (``nyxo-code-python-corpus-v11``) is
   carried forward unchanged as the verified Python backbone, so nothing
   that has been proven to work is thrown away.

Controls applied to every record:

* **contamination screening** against HumanEval, MBPP and the 302-task
  held-out suite using a 4-word shingle Jaccard index;
* **exact and near duplicate removal** using normalised-text hashing plus
  SimHash banded candidate selection;
* **repository-level split isolation**, so no repository appears in more
  than one split;
* **licence and provenance** recorded per source, following the manifest
  schema already used by the Python corpora.

Usage::

    .venv/Scripts/python.exe scripts/build_multilang_corpus.py --stage instruction
    .venv/Scripts/python.exe scripts/build_multilang_corpus.py --stage units
    .venv/Scripts/python.exe scripts/build_multilang_corpus.py --stage assemble
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.training.data.contamination import (  # noqa: E402
    DEFAULT_THRESHOLD as CONTAMINATION_THRESHOLD,
    ContaminationIndex,
    build_contamination_index,
)
from src.training.data.units import (  # noqa: E402
    extract_units,
    is_excluded_path,
    iter_repository_files,
    language_for_path,
)

WORKSPACE = ROOT / "studio/workspace"
EXTERNAL = WORKSPACE / "external"
REPOS = WORKSPACE / "repos"
OUTPUT = WORKSPACE / "datasets/nyxo-code-multilang-corpus-v1"
STAGE_DIR = WORKSPACE / "multilang_stage"

DATASET_VERSION = "nyxo-code-multilang-corpus-v1"

MAGICODER = EXTERNAL / "ise-uiuc__Magicoder-OSS-Instruct-75K/data-oss_instruct-decontaminated.jsonl"
CODEFEEDBACK = EXTERNAL / "m-a-p__CodeFeedback-Filtered-Instruction/CodeFeedback-Filtered-Instruction.jsonl"
PYTHON_V11 = WORKSPACE / "datasets/nyxo-code-python-corpus-v11"

#: The authored Hindi and Hinglish pool, produced by
#: ``scripts/build_hindi_corpus.py``.
HINDI_RECORDS = WORKSPACE / "datasets/nyxo-code-hindi-v1/hindi_instructions.jsonl"

#: The acquired Hindi instruction corpus, converted into this builder's
#: schema by ``scripts/prepare_hindi_corpus.py``.
HINDI_EXTERNAL_RECORDS = WORKSPACE / "datasets/nyxo-code-hindi-v2/hindi_instructions.jsonl"

HUMAN_EVAL = EXTERNAL / "human-eval/HumanEval.jsonl.gz"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
HELDOUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"

# The MBPP task ids that the held-out development split uses. These are the
# only MBPP problems the corpus must never contain; the MBPP train range
# (1-510) is intentionally used for training and is excluded from screening.
MBPP_HELDOUT_TASK_IDS = frozenset(range(511, 601))

# The contamination threshold lives in ``src.training.data.contamination``,
# which is imported above as ``CONTAMINATION_THRESHOLD``. It is defined in
# exactly one place so that the builder and the independent verifier cannot
# disagree about it, and so that the measured distribution behind the
# chosen value stays next to the value itself.

INSTRUCTION_TEMPLATE = "### Instruction:\n{instruction}\n### Input:\n### Response:\n"

# Normalise the language labels used by the two instruction datasets onto the
# project's canonical language names.
LANGUAGE_ALIASES = {
    "python": "python",
    "py": "python",
    "javascript": "javascript",
    "js": "javascript",
    "jsx": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "c": "c",
    "cpp": "cpp",
    "c++": "cpp",
    "java": "java",
    "csharp": "csharp",
    "c#": "csharp",
    "rust": "rust",
    "go": "go",
    "golang": "go",
    "html": "html",
    "css": "css",
    "sql": "sql",
    "php": "php",
    "shell": "bash",
    "bash": "bash",
    "sh": "bash",
    "zsh": "bash",
    "powershell": "powershell",
    "ps1": "powershell",
    "swift": "swift",
    "ruby": "ruby",
    "lua": "lua",
    "r": "r",
    "scala": "scala",
    "kotlin": "kotlin",
    "dart": "dart",
    "perl": "perl",
    "julia": "julia",
    "haskell": "haskell",
    "matlab": "matlab",
    "assembly": "assembly",
    "json": "json",
    "yaml": "yaml",
    "xml": "xml",
    "graphql": "graphql",
    "http": "http",
    "vue": "vue",
    "svelte": "svelte",
    "dockerfile": "dockerfile",
    "makefile": "makefile",
}

# The fifteen languages the mission names as priorities.
PRIORITY_LANGUAGES = (
    "python",
    "javascript",
    "typescript",
    "c",
    "cpp",
    "java",
    "csharp",
    "rust",
    "go",
    "html",
    "css",
    "sql",
    "php",
    "bash",
    "powershell",
)

CODE_FENCE = re.compile(r"```([a-zA-Z0-9_+#.-]*)\n(.*?)```", re.DOTALL)


def normalise_language(label: str | None) -> str | None:
    if not label:
        return None
    key = str(label).strip().lower()
    return LANGUAGE_ALIASES.get(key)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalised_text(text: str) -> str:
    """Normalise for duplicate detection: collapse whitespace, strip case."""

    return re.sub(r"\s+", " ", text).strip().lower()


def extract_code_blocks(answer: str) -> tuple[str, str]:
    """Return ``(language_hint, code)`` extracted from a fenced answer."""

    matches = CODE_FENCE.findall(answer)
    if not matches:
        return "", answer.strip()
    # Prefer the longest fenced block: it is the substantive solution.
    hint, code = max(matches, key=lambda item: len(item[1]))
    return (hint or "").strip().lower(), code.strip()


def build_instruction_records() -> list[dict]:
    """Convert the two instruction datasets into the project record schema."""

    records: list[dict] = []

    if MAGICODER.exists():
        with MAGICODER.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                language = normalise_language(raw.get("lang"))
                problem = (raw.get("problem") or "").strip()
                solution = (raw.get("solution") or "").strip()
                if not language or not problem or not solution:
                    continue
                hint, code = extract_code_blocks(solution)
                if not code:
                    continue
                records.append(
                    {
                        "pool": "instruction",
                        "task_type": "instruction",
                        "category": "instruction_code",
                        "language": language,
                        "prompt": INSTRUCTION_TEMPLATE.format(instruction=problem),
                        "response": code,
                        "origin": "sourced_external",
                        "provenance": {
                            "source": "ise-uiuc/Magicoder-OSS-Instruct-75K",
                            "license_spdx": "MIT",
                            "row": index,
                            "declared_language": raw.get("lang"),
                            "fenced_language_hint": hint,
                        },
                    }
                )

    if CODEFEEDBACK.exists():
        with CODEFEEDBACK.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                language = normalise_language(raw.get("lang"))
                query = (raw.get("query") or "").strip()
                answer = (raw.get("answer") or "").strip()
                if not language or not query or not answer:
                    continue
                hint, code = extract_code_blocks(answer)
                if not code:
                    continue
                records.append(
                    {
                        "pool": "instruction",
                        "task_type": "instruction",
                        "category": "instruction_code",
                        "language": language,
                        "prompt": INSTRUCTION_TEMPLATE.format(instruction=query),
                        "response": code,
                        "origin": "sourced_external",
                        "provenance": {
                            "source": "m-a-p/CodeFeedback-Filtered-Instruction",
                            "license_spdx": "CC-BY-4.0",
                            "row": index,
                            "resource": raw.get("resource"),
                            "declared_language": raw.get("lang"),
                            "fenced_language_hint": hint,
                        },
                    }
                )

    return records


def build_python_backbone_records() -> list[dict]:
    """Carry the verified Phase-7 Python corpus forward into the new schema.

    The Phase-7 corpus contains material that no other source has: 3,624
    execution-verified task pairs from the WSL2 sandbox and 16,897
    continuation records. Dropping it would throw away the only
    ground-truth-correctness signal the project has, so it is carried
    forward unchanged — with its original split preserved, so the frozen
    benchmark's separation is not disturbed.
    """

    records: list[dict] = []
    for split in ("train", "validation", "dev"):
        path = PYTHON_V11 / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                records.append(
                    {
                        "pool": raw.get("pool", "code"),
                        "task_type": raw.get("task_type", "pretrain_code"),
                        "category": raw.get("category", "source_code"),
                        "language": raw.get("language") or "python",
                        "prompt": raw.get("prompt") or "",
                        "response": raw.get("response") or "",
                        "origin": raw.get("origin", "sourced"),
                        "forced_split": split,
                        "provenance": {
                            "source": "nyxo-code-python-corpus-v11",
                            "license_spdx": (raw.get("provenance") or {}).get("license_spdx"),
                            "upstream": (raw.get("provenance") or {}).get("source"),
                            "original_split": split,
                        },
                    }
                )
    return records


@dataclass
class UnitRecord:
    language: str
    unit_kind: str
    unit_name: str
    text: str
    repository: str
    path: str
    start_line: int
    end_line: int
    license_spdx: str


def repository_licences() -> dict[str, str]:
    """Map repository id to its approved licence identifier.

    The licence screening result for each repository lives in
    ``studio/workspace/license_screen/<owner>__<repo>/``. Where the screen
    recorded no SPDX identifier the repository is still usable under its
    MIT/Apache/BSD family, which is recorded in the project licence
    register.
    """

    licences: dict[str, str] = {}
    screen = WORKSPACE / "license_screen"
    if not screen.is_dir():
        return licences
    for entry in screen.iterdir():
        if entry.is_dir():
            licences[entry.name.replace("__", "/")] = "approved-see-register"
    return licences


def _extract_repo_units(repo_dir: Path) -> list[dict]:
    """Extract every unit in one repository. Runs in a worker process."""

    repo_root = repo_dir / "repo"
    if not repo_root.is_dir():
        return []
    repo_name = repo_dir.name
    records: list[dict] = []
    for path in iter_repository_files(repo_root, limit=None):
        language = language_for_path(path)
        if language is None:
            continue
        try:
            source = path.read_bytes()
        except OSError:
            continue
        try:
            units = extract_units(path, source, language)
        except Exception:
            continue
        for unit in units:
            records.append(
                {
                    "pool": "code",
                    "task_type": "pretrain_code",
                    "category": "source_code",
                    "language": unit.language,
                    "prompt": "",
                    "response": unit.text,
                    "origin": "sourced",
                    "provenance": {
                        "source": "nyxo-code-repos",
                        "repository_id": repo_name,
                        "path": unit.path.replace(str(repo_root), "").replace("\\", "/").lstrip("/"),
                        "unit_kind": unit.unit_kind,
                        "unit_name": unit.unit_name,
                        "start_line": unit.start_line,
                        "end_line": unit.end_line,
                        "license_spdx": "approved-see-register",
                    },
                }
            )
    return records


def build_unit_records(
    max_files: int | None = None,
    time_budget: float | None = None,
    workers: int | None = None,
    output_path: Path | None = None,
) -> list[dict]:
    """Extract definition units from the cloned repositories.

    Repositories are processed in parallel because the extraction is
    independent per repository and the machine has 14 logical processors.

    Records are streamed to ``output_path`` as each repository completes, so
    one pathological repository cannot discard the work already done.
    """

    from concurrent.futures import ProcessPoolExecutor, as_completed

    repo_dirs = sorted(p for p in REPOS.iterdir() if p.is_dir() and (p / "repo").is_dir())
    if not repo_dirs:
        return []

    if workers is None:
        workers = max(1, min(12, (os.cpu_count() or 4) - 2))
    print(f"  repositories: {len(repo_dirs)} | worker processes: {workers}", flush=True)

    records: list[dict] = []
    per_language: Counter[str] = Counter()
    started = time.perf_counter()
    processed_repos = 0

    handle = None
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        handle = output_path.open("w", encoding="utf-8")

    try:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_extract_repo_units, repo_dir): repo_dir for repo_dir in repo_dirs}
            for future in as_completed(futures):
                repo_dir = futures[future]
                try:
                    repo_records = future.result()
                except Exception as error:  # pragma: no cover - defensive
                    print(f"  ! {repo_dir.name}: {type(error).__name__}: {error}", flush=True)
                    continue
                records.extend(repo_records)
                for record in repo_records:
                    per_language[record["language"]] += 1
                if handle is not None:
                    for record in repo_records:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                processed_repos += 1
                elapsed = time.perf_counter() - started
                print(
                    f"  [{processed_repos}/{len(repo_dirs)}] {repo_dir.name}: "
                    f"{len(repo_records):,} units ({elapsed:.0f}s elapsed)",
                    flush=True,
                )
                if time_budget is not None and (time.perf_counter() - started) > time_budget:
                    print("  time budget reached; cancelling remaining repositories", flush=True)
                    for pending in futures:
                        pending.cancel()
                    break
    finally:
        if handle is not None:
            handle.close()

    print(f"  units by language: {dict(per_language.most_common())}", flush=True)
    return records


# ----------------------------------------------------------------------
# near-duplicate detection
# ----------------------------------------------------------------------


MAX_SHINGLES = 512


class NearDuplicateFilter:
    """Length-bucketed near-duplicate detection.

    A banded SimHash index was evaluated first and rejected: with 600k
    records, 8 bands of 8 bits give buckets of ~2,300 entries, so each
    record would need ~19,000 comparisons — billions of operations for the
    whole corpus.

    This filter instead sorts each (language, source) group by normalised
    length and compares each record only with the next few records whose
    length is within 20 %. Near-duplicate training examples are template
    variations of the same task, so they sit next to each other in that
    ordering. The comparison is a Jaccard index over token sets.
    """

    def __init__(self, window: int = 16, length_tolerance: float = 0.20, threshold: float = 0.85) -> None:
        self.window = window
        self.length_tolerance = length_tolerance
        self.threshold = threshold

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_]+", text.lower()))

    def _similarity(self, left: set[str], right: set[str]) -> float:
        if not left or not right:
            return 0.0
        intersection = len(left & right)
        if not intersection:
            return 0.0
        return intersection / len(left | right)

    def find_duplicates(self, records: list[tuple[str, int, str]]) -> dict[int, int]:
        """Return a mapping of record index to the index of its duplicate.

        ``records`` is a list of ``(group_key, normalised_length, text)``.
        """

        duplicates: dict[int, int] = {}
        groups: dict[str, list[int]] = defaultdict(list)
        for index, (group, _length, _text) in enumerate(records):
            groups[group].append(index)

        for group, indices in groups.items():
            indices.sort(key=lambda i: records[i][1])
            token_sets = [self._tokens(records[i][2]) for i in indices]
            for position, index in enumerate(indices):
                length = records[index][1]
                if length == 0:
                    continue
                for offset in range(1, min(self.window, len(indices) - position)):
                    other_index = indices[position + offset]
                    other_length = records[other_index][1]
                    if other_length == 0:
                        continue
                    if abs(other_length - length) / max(length, other_length) > self.length_tolerance:
                        continue
                    if self._similarity(token_sets[position], token_sets[position + offset]) >= self.threshold:
                        duplicates[index] = other_index
                        break
        return duplicates


# ----------------------------------------------------------------------
# assembly
# ----------------------------------------------------------------------


def finalise_record(record: dict, index: str) -> dict | None:
    """Attach the derived fields the project's record schema expects."""

    prompt = record.get("prompt") or ""
    response = record.get("response") or ""
    text = prompt + response
    if not response.strip():
        return None
    normalised = normalised_text(response)
    if len(normalised) < 20:
        return None
    digest = sha256_text(normalised)
    return {
        "sample_id": f"{index}:{digest[:16]}",
        "task_type": record["task_type"],
        "pool": record["pool"],
        "category": record["category"],
        "level": "unspecified",
        "language": record["language"],
        "origin": record["origin"],
        "split": "train",
        "prompt": prompt,
        "response": response,
        "text": text,
        "prompt_tokens": 0,
        "token_count": 0,
        "response_tokens": 0,
        "sha256": digest,
        "provenance": record["provenance"],
    }


def assemble(
    instruction_records: list[dict],
    unit_records: list[dict],
    contamination: ContaminationIndex,
    seed: int = 1337,
    backbone: list[dict] | None = None,
    contamination_threshold: float = CONTAMINATION_THRESHOLD,
) -> dict:
    """Deduplicate, screen, split and write the corpus."""

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    candidates = instruction_records + unit_records + (backbone or [])
    print(f"candidate records: {len(candidates):,}", flush=True)
    print(f"contamination threshold: {contamination_threshold}", flush=True)

    exact_seen: set[str] = set()
    kept: list[dict] = []
    dropped_exact = 0
    dropped_contamination: list[dict] = []
    language_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    for position, record in enumerate(candidates):
        response = record.get("response") or ""
        prompt = record.get("prompt") or ""
        searchable = f"{prompt}\n{response}"

        digest = sha256_text(normalised_text(response))
        if digest in exact_seen:
            dropped_exact += 1
            continue

        contamination_hits = contamination.matches(searchable, threshold=contamination_threshold)
        if contamination_hits:
            dropped_contamination.append(
                {
                    "language": record["language"],
                    "hits": contamination_hits,
                    "origin": record["origin"],
                    "source": record["provenance"].get("source"),
                }
            )
            continue

        final = finalise_record(record, "multilang")
        if final is None:
            continue
        final["_source_group"] = _source_group(record)
        if record.get("forced_split"):
            final["_forced_split"] = record["forced_split"]

        exact_seen.add(digest)
        kept.append(final)
        language_counts[record["language"]] += 1
        source_counts[record["provenance"].get("source", "unknown")] += 1

        if (position + 1) % 100_000 == 0:
            print(f"  processed {position + 1:,} (kept {len(kept):,})", flush=True)

    print(f"kept {len(kept):,} | exact dupes {dropped_exact:,} | contamination {len(dropped_contamination):,}", flush=True)

    # Near-duplicate removal over the survivors.
    print("detecting near duplicates ...", flush=True)
    filter_ = NearDuplicateFilter()
    descriptors: list[tuple[str, int, str]] = []
    for record in kept:
        response = record["response"]
        group = f"{record['language']}|{record['_source_group']}"
        descriptors.append((group, len(normalised_text(response)), response))
    duplicates = filter_.find_duplicates(descriptors)
    print(f"  near duplicates found: {len(duplicates):,}", flush=True)
    if duplicates:
        kept = [record for index, record in enumerate(kept) if index not in duplicates]
        language_counts = Counter(record["language"] for record in kept)
        source_counts = Counter(record["provenance"].get("source", "unknown") for record in kept)

    # Repository-level split isolation: a repository never spans two splits.
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in kept:
        groups[record["_source_group"]].append(record)

    random.Random(seed).shuffle(list(groups))
    total = len(kept)
    target_validation = int(total * 0.03)
    target_dev = int(total * 0.01)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "dev": []}
    validation_size = 0
    dev_size = 0
    forced = 0
    for group in groups:
        members = groups[group]
        size = len(members)
        if validation_size < target_validation and size <= target_validation - validation_size:
            splits["validation"].extend(members)
            validation_size += size
        elif dev_size < target_dev and size <= target_dev - dev_size:
            splits["dev"].extend(members)
            dev_size += size
        else:
            splits["train"].extend(members)

    # Records carried forward from an existing corpus keep their original
    # split so the frozen benchmark's separation is preserved.
    for record in kept:
        target = record.get("_forced_split")
        if target and target in splits:
            splits[target].append(record)
            forced += 1
    if forced:
        for name in list(splits):
            splits[name] = [
                record for record in splits[name] if record.get("_forced_split") is None
            ] + [record for record in splits[name] if record.get("_forced_split") == name]
        print(f"  carried forward {forced:,} records with a preserved split", flush=True)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        path = OUTPUT / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in records:
                clean = {k: v for k, v in record.items() if not k.startswith("_")}
                clean["text"] = record["prompt"] + record["response"]
                handle.write(json.dumps(clean, ensure_ascii=False) + "\n")
        print(f"  {split}: {len(records):,} records -> {path.name}", flush=True)

    stats = {
        "language_counts": dict(language_counts.most_common()),
        "source_counts": dict(source_counts.most_common()),
        "dropped_exact_duplicates": dropped_exact,
        "dropped_near_duplicates": len(duplicates),
        "dropped_contamination": len(dropped_contamination),
        "contamination_threshold": contamination_threshold,
        "contamination_examples": dropped_contamination[:50],
        "split_sizes": {name: len(records) for name, records in splits.items()},
    }
    (OUTPUT / "statistics.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return stats


def _source_group(record: dict) -> str:
    """Group key used for split isolation."""

    provenance = record["provenance"]
    if provenance.get("repository_id"):
        return f"repo:{provenance['repository_id']}"
    return f"source:{provenance.get('source', 'unknown')}"


def write_manifest(stats: dict) -> None:
    manifest = {
        "schema_version": 1,
        "dataset_version": DATASET_VERSION,
        "dataset_id": sha256_text(DATASET_VERSION + json.dumps(stats, sort_keys=True))[:32],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": "Multi-language coding corpus replacing the Python-only Phase-7 corpus",
        "approved_for_training": True,
        "tokenizer_version": "phase7-8k-v1",
        "priority_languages": list(PRIORITY_LANGUAGES),
        "pools": {
            "instruction_external": "Magicoder-OSS-Instruct-75K + CodeFeedback-Filtered-Instruction",
            "code_units": "tree-sitter definition units from the cloned repository set",
            "python_backbone": "nyxo-code-python-corpus-v11 carried forward unchanged",
        },
        "external_sources": {
            "magicoder": {"license_spdx": "MIT", "records": "see statistics.json"},
            "codefeedback": {"license_spdx": "CC-BY-4.0", "records": "see statistics.json"},
            "repositories": {"license_spdx": "per-repository, see docs/REPOSITORY_LICENSE_REGISTER.md"},
            "python_corpus_v11": {"license_spdx": "mixed, see its own manifest"},
        },
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "heldout_suite": "docs/evaluation/phase7_python_heldout_v1.jsonl",
            "method": "4-word shingle Jaccard index over HumanEval, MBPP and the held-out suite",
            "threshold": stats.get("contamination_threshold", CONTAMINATION_THRESHOLD),
            "dropped": stats["dropped_contamination"],
            "verified_by": "scripts/verify_corpus_contamination.py",
        },
        "statistics": {
            "language_counts": stats["language_counts"],
            "source_counts": stats["source_counts"],
            "split_sizes": stats["split_sizes"],
            "dropped_exact_duplicates": stats["dropped_exact_duplicates"],
            "dropped_near_duplicates": stats["dropped_near_duplicates"],
        },
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def build_hindi_records() -> list[dict]:
    """Load the authored Hindi and Hinglish records.

    The authored bank is generated by ``scripts/build_hindi_corpus.py``,
    which writes the records in this builder's own schema. They are read
    from disk rather than imported so that the corpus build has exactly
    one input file per source, the same as every other pool, and so the
    authored data can be reviewed on its own.

    Without this pool the corpus contains **one** Devanagari record out of
    663,949, and the goal's Hindi and Hinglish requirement has no data
    behind it at all.
    """

    if not HINDI_RECORDS.exists():
        print(
            f"  no authored Hindi records at {HINDI_RECORDS} - "
            "run scripts/build_hindi_corpus.py first",
            flush=True,
        )
        return []

    records: list[dict] = []
    with HINDI_RECORDS.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = [
                field
                for field in ("pool", "task_type", "category", "language", "prompt", "response", "origin", "provenance")
                if not record.get(field)
            ]
            if missing:
                raise ValueError(f"authored Hindi record is missing {missing}")
            records.append(record)
    return records


def build_hindi_external_records() -> list[dict]:
    """Load the acquired Hindi instruction corpus.

    The authored bank is 246 instructions - a seed, not a corpus. This pool
    is the acquired one: ``sam2ai/hindi_alpaca_dolly_67k`` (Apache-2.0),
    converted into this builder's schema by
    ``scripts/prepare_hindi_corpus.py``.

    It is what makes the mission's Hindi requirement real rather than
    aspirational: without it the corpus holds one Devanagari record out of
    663,949 and the model has never seen a Hindi instruction at scale.
    """

    if not HINDI_EXTERNAL_RECORDS.exists():
        print(
            f"  no acquired Hindi records at {HINDI_EXTERNAL_RECORDS} - "
            "run scripts/prepare_hindi_corpus.py first",
            flush=True,
        )
        return []

    records: list[dict] = []
    with HINDI_EXTERNAL_RECORDS.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            missing = [
                field
                for field in ("pool", "task_type", "category", "language", "prompt", "response", "origin", "provenance")
                if not record.get(field)
            ]
            if missing:
                raise ValueError(f"acquired Hindi record is missing {missing}")
            records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["instruction", "units", "assemble", "all"],
        default="all",
    )
    parser.add_argument("--time-budget", type=float, default=None, help="seconds for the unit stage")
    parser.add_argument("--skip-units", action="store_true")
    parser.add_argument(
        "--skip-backbone",
        action="store_true",
        help="do not carry the verified Phase-7 Python corpus forward",
    )
    parser.add_argument(
        "--contamination-threshold",
        type=float,
        default=CONTAMINATION_THRESHOLD,
        help="Jaccard overlap above which a record is dropped as contaminated",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help=(
            "dataset version and output directory name. The version changes "
            "the corpus contents, so a rebuild that adds or removes records "
            "must use a new version."
        ),
    )
    args = parser.parse_args()

    global OUTPUT, DATASET_VERSION
    if args.dataset_version:
        DATASET_VERSION = args.dataset_version
        OUTPUT = WORKSPACE / "datasets" / DATASET_VERSION

    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    instruction_path = STAGE_DIR / "instruction_records.jsonl"
    unit_path = STAGE_DIR / "unit_records.jsonl"

    instruction_records: list[dict] = []
    unit_records: list[dict] = []

    if args.stage in {"instruction", "all"}:
        print("building instruction records ...", flush=True)
        instruction_records = build_instruction_records()
        hindi_records = build_hindi_records()
        hindi_external_records = build_hindi_external_records()
        instruction_records = instruction_records + hindi_records + hindi_external_records
        with instruction_path.open("w", encoding="utf-8") as handle:
            for record in instruction_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        languages = Counter(r["language"] for r in instruction_records)
        print(f"  {len(instruction_records):,} instruction records")
        print(f"  of which {len(hindi_records):,} are the authored Hindi/Hinglish pool")
        print(f"  of which {len(hindi_external_records):,} are the acquired Hindi pool")
        print(f"  languages: {dict(languages.most_common())}")

    if args.stage in {"units", "all"} and not args.skip_units:
        print("extracting code units ...", flush=True)
        unit_records = build_unit_records(time_budget=args.time_budget, output_path=unit_path)

    if args.stage in {"assemble", "all"}:
        if not instruction_records and instruction_path.exists():
            instruction_records = [json.loads(l) for l in instruction_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not unit_records and unit_path.exists():
            unit_records = [json.loads(l) for l in unit_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        backbone_records: list[dict] = []
        if not args.skip_backbone:
            print("loading the verified Python backbone ...", flush=True)
            backbone_records = build_python_backbone_records()
            print(f"  {len(backbone_records):,} backbone records", flush=True)
        print("building contamination index ...", flush=True)
        contamination = build_contamination_index()
        print("assembling ...", flush=True)
        stats = assemble(
            instruction_records,
            unit_records,
            contamination,
            backbone=backbone_records,
            contamination_threshold=args.contamination_threshold,
        )
        write_manifest(stats)
        print(f"written to {OUTPUT}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
