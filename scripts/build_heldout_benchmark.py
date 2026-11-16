"""Build and verify the Phase 7 held-out Python benchmark (Level 2).

Sources:
  * MBPP 511-600 (90 tasks, dev split, never trained; CC-BY-4.0)
  * HumanEval (164 tasks, dev split, never trained; MIT)
  * 59 authored tasks (authored_tasks_v1.py; never trained; LicenseRef-Authored)

Every authored reference solution is executed against its behavioural tests in
the WSL2 sandbox before it is admitted. Exact and 4-gram near-duplicate leakage
against corpus v9 train is measured for the authored tasks and recorded.

The output uses the dev-split schema so scripts/evaluate_python_dev.py can score
it directly. A deterministic subset of the authored tasks is marked hidden and
must not be used for iteration decisions; it is reserved for final mastery runs.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from authored_tasks_v1 import TASKS as AUTHORED  # noqa: E402
from verify_short_tasks import build_workspace, run_sandbox  # noqa: E402

DEV = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v5/dev.jsonl"
TRAIN = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v9/train.jsonl"
WORKSPACE = ROOT / "studio/workspace/authored_verify_v1"
OUTPUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"
MANIFEST = ROOT / "docs/evaluation/phase7_python_heldout_v1_manifest.json"
HIDDEN_COUNT = 20
SHINGLE = 4
JACCARD_LIMIT = 0.6
TOKEN = re.compile(r"[a-z0-9_]+")


def normalise(text: str) -> str:
    return " ".join(TOKEN.findall(text.lower()))


def shingles(text: str) -> set[tuple[str, ...]]:
    tokens = TOKEN.findall(text.lower())
    if len(tokens) < SHINGLE:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + SHINGLE]) for i in range(len(tokens) - SHINGLE + 1)}


def verify_authored() -> tuple[list[dict], list[dict]]:
    sandbox_tasks = [
        {
            "task_id": task["task_id"],
            "solution": task["solution"],
            "prelude": task["prelude"],
            "tests": task["tests"],
        }
        for task in AUTHORED
    ]
    build_workspace(WORKSPACE, sandbox_tasks)
    results = run_sandbox(WORKSPACE, "Ubuntu-24.04")
    verified, rejected = [], []
    for task in AUTHORED:
        outcome = results.get(task["task_id"]) or {"passed": False, "stage": "missing"}
        if outcome.get("passed"):
            verified.append(task)
        else:
            rejected.append(
                {
                    "task_id": task["task_id"],
                    "stage": outcome.get("stage"),
                    "error": (outcome.get("error") or "")[:300],
                }
            )
    return verified, rejected


def leakage(authored: list[dict]) -> dict:
    index: dict[tuple[str, ...], list[int]] = {}
    sets: list[set[tuple[str, ...]]] = []
    exact: set[str] = set()
    for position, task in enumerate(authored):
        text = "\n".join(
            line
            for line in (task["prompt"] + "\n" + task["solution"]).splitlines()
            if not line.startswith("###")
        )
        grams = shingles(text)
        sets.append(grams)
        exact.add(hashlib.sha256(normalise(text).encode()).hexdigest())
        for gram in grams:
            index.setdefault(gram, []).append(position)
    max_jaccard = [0.0] * len(authored)
    worst = [None] * len(authored)
    exact_hits = 0
    with TRAIN.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            text = record.get("text") or ((record.get("prompt") or "") + (record.get("response") or ""))
            if hashlib.sha256(normalise(text).encode()).hexdigest() in exact:
                exact_hits += 1
            grams = shingles(text)
            hits: Counter[int] = Counter()
            for gram in grams:
                for position in index.get(gram, ()):  # noqa: E501
                    hits[position] += 1
            for position, shared in hits.items():
                union = len(grams) + len(sets[position]) - shared
                score = shared / union if union else 0.0
                if score > max_jaccard[position]:
                    max_jaccard[position] = score
                    worst[position] = record.get("sample_id")
    return {
        "exact_match_records": exact_hits,
        "max_jaccard": max([round(value, 4) for value in max_jaccard] or [0.0]),
        "above_limit": [
            {
                "task_id": authored[i]["task_id"],
                "jaccard": round(max_jaccard[i], 4),
                "train_sample": worst[i],
            }
            for i in range(len(authored))
            if max_jaccard[i] >= JACCARD_LIMIT
        ],
        "checked_train_records": sum(1 for _ in TRAIN.open(encoding="utf-8")),
    }


def to_dev_schema(task: dict, visibility: str) -> dict:
    return {
        "sample_id": task["task_id"],
        "dataset": "authored",
        "source_id": task["task_id"],
        "entry_point": task.get("entry_point"),
        "prompt": task["prompt"],
        "solution": task["solution"],
        "prelude": task["prelude"],
        "tests": task["tests"],
        "license_spdx": task["license_spdx"],
        "split": "heldout",
        "category": task["category"],
        "level": task["level"],
        "origin": task["origin"],
        "visibility": visibility,
    }


def main() -> int:
    dev_tasks = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev_tasks = [
        {
            **task,
            "category": task.get("category") or ("human_eval" if task["dataset"] == "human-eval" else "mbpp"),
            "visibility": "visible",
        }
        for task in dev_tasks
    ]

    verified, rejected = verify_authored()
    report = leakage(verified)

    order = sorted(verified, key=lambda task: hashlib.sha256(task["task_id"].encode()).hexdigest())
    hidden_ids = {task["task_id"] for task in order[:HIDDEN_COUNT]}
    authored_records = [
        to_dev_schema(task, "hidden" if task["task_id"] in hidden_ids else "visible")
        for task in verified
    ]
    records = dev_tasks + authored_records

    OUTPUT.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    manifest = {
        "benchmark_version": "phase7-python-heldout-v1",
        "created_at": "2026-11-11",
        "output": str(OUTPUT.relative_to(ROOT)),
        "sha256": digest,
        "total_tasks": len(records),
        "visible_tasks": sum(1 for record in records if record["visibility"] == "visible"),
        "hidden_tasks": sum(1 for record in records if record["visibility"] == "hidden"),
        "hidden_task_ids": sorted(hidden_ids),
        "by_source": dict(Counter(record["dataset"] for record in records)),
        "by_category": dict(Counter(record["category"] for record in records)),
        "authored_verified": len(verified),
        "authored_rejected": rejected,
        "leakage": report,
        "licenses": {
            "mbpp": "CC-BY-4.0 (google-research/datasets, commit 0eebfd403ba438bfd14cb70b9b24a7745c997083)",
            "human-eval": "MIT (openai/human-eval)",
            "authored": "LicenseRef-Authored-NYXO (written for this program; no external source)",
        },
        "usage_rule": "authored hidden tasks are reserved for final mastery runs and must not guide training or checkpoint selection",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("total_tasks", "visible_tasks", "hidden_tasks", "by_source", "authored_verified")}, indent=1))
    print(json.dumps({"rejected": rejected, "leakage": {k: v for k, v in report.items() if k != "above_limit"}, "leakage_above_limit": report["above_limit"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
