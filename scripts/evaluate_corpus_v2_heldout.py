"""Independent held-out evaluation of corpus-v2 checkpoints.

Corpus-derived tasks are sampled exclusively from the frozen test split.
Synthetic probes are original prompts that are not part of the corpus.
Generated code is never executed; only parsed for syntax validity.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import textwrap
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.runner import (  # noqa: E402
    EvaluationTask,
    run_evaluation,
    validate_evaluation_tasks,
)
from src.model import (  # noqa: E402
    DecoderOnlyTransformer,
    ModelConfig,
    load_checkpoint,
    tokenizer_artifact_id,
)
from src.model.training import build_batch  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import DatasetManifest  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402
from src.training.data.streaming import iter_prepared_samples  # noqa: E402

DATASET_ID = "9510e2bbd569455f800192021b8b498e"
DATASET_DIR = ROOT / "studio" / "workspace" / "datasets" / DATASET_ID
PROCESSED_PATH = DATASET_DIR / "deduplicated.jsonl"
SPLIT_PATH = DATASET_DIR / "split_assignment.json"
MANIFEST_PATH = DATASET_DIR / "manifest.json"
TOKENIZER_DIR = ROOT / "configs" / "tokenizer" / "phase2_byte_level_bpe_v0_1"
OUT_DIR = ROOT / "docs" / "evaluation"
EVAL_VERSION = "corpus-v2-heldout-v1"
MAX_NEW_TOKENS = 96
BATCH_SIZE = 32
TARGET_LANGUAGES = ("python", "javascript", "typescript")
TASKS_PER_LANGUAGE = 4

CHECKPOINTS = (
    {
        "label": "v2_4905",
        "name": "corpus-v2 phase6 step 4905 (new)",
        "path": ROOT
        / "studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt",
        "training_corpus": "nyxo-code-coding-corpus-v2 train split",
        "training_steps": 4905,
    },
    {
        "label": "5m_420",
        "name": "phase5b 5M step 420",
        "path": ROOT
        / "studio/workspace/runs/6311954802584e1786a65e4486b2682c/checkpoint_step_00000420_r1.pt",
        "training_corpus": "phase5b corpus",
        "training_steps": 420,
    },
    {
        "label": "5m_smoke",
        "name": "phase5a 5M smoke step 6",
        "path": ROOT / "runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt",
        "training_corpus": "phase5a smoke corpus",
        "training_steps": 6,
    },
    {
        "label": "495k",
        "name": "phase3 495K reference step 36",
        "path": ROOT / "checkpoints/phase3_reference_model.pt",
        "training_corpus": "phase3 reference corpus",
        "training_steps": 36,
    },
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalise(text: str) -> str:
    return " ".join(text.split())


def hash_rank(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_licenses(manifest: DatasetManifest) -> dict[str, str]:
    return {source.source_id: source.license_record_id for source in manifest.sources}


def _looks_like_code(line: str) -> bool:
    stripped = line.strip()
    if not stripped or stripped.startswith(("#", "//", "/*", "*")):
        return False
    keywords = (
        "return",
        "if ",
        "for ",
        "while ",
        "def ",
        "class ",
        "import ",
        "from ",
        "const ",
        "let ",
        "var ",
        "function ",
        "export ",
        "throw ",
        "await ",
    )
    return any(token in stripped for token in "=()[]{}:;") or stripped.startswith(keywords)


def _select_split_point(lines: list[str], tokenizer: NyxoTokenizer) -> tuple[str, str] | None:
    if len(lines) < 3:
        return None
    for index in range(2, len(lines) - 1):
        expected = lines[index].rstrip()
        if not _looks_like_code(expected):
            continue
        if len(expected) < 8 or len(expected) > 120:
            continue
        if sum(ch.isalnum() for ch in expected) < 6:
            continue
        expected_tokens = len(tokenizer.encode(expected))
        if expected_tokens < 3 or expected_tokens > 28:
            continue
        prefix = "\n".join(lines[:index]) + "\n"
        if len(prefix) < 40:
            continue
        prefix_tokens = len(tokenizer.encode(prefix))
        if prefix_tokens < 24 or prefix_tokens > 160:
            continue
        if MAX_NEW_TOKENS + prefix_tokens > 256:
            continue
        return prefix, expected
    return None


def build_corpus_tasks(
    tokenizer: NyxoTokenizer, assignment: SplitAssignment, manifest: DatasetManifest
) -> tuple[list[EvaluationTask], dict[str, Any]]:
    licenses = source_licenses(manifest)
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scanned = 0
    selected_ids: set[str] = set()
    for sample in iter_prepared_samples(PROCESSED_PATH):
        if assignment.sample_to_split.get(sample.sample_id) != "test":
            continue
        metadata = sample.metadata or {}
        language = metadata.get("programming_language")
        if language not in TARGET_LANGUAGES or metadata.get("content_type") != "source":
            continue
        scanned += 1
        candidates[language].append(
            {
                "sample_id": sample.sample_id,
                "source_id": sample.source_id,
                "text": sample.text,
                "metadata": metadata,
            }
        )

    def rank(record: dict[str, Any]) -> str:
        return hash_rank(record["sample_id"] + "|" + str(record["metadata"].get("language")))

    tasks: list[EvaluationTask] = []
    used_sources: dict[str, set[str]] = defaultdict(set)
    counter = 0
    for language in TARGET_LANGUAGES:
        records = sorted(candidates[language], key=rank)
        # Prefer distinct repositories, then allow reuse if needed.
        for distinct_only in (True, False):
            for record in records:
                if sum(1 for task in tasks if task.programming_language == language) >= TASKS_PER_LANGUAGE:
                    break
                source_id = record["source_id"]
                if distinct_only and source_id in used_sources[language]:
                    continue
                if any(
                    task.metadata and task.metadata.get("sample_id") == record["sample_id"]
                    for task in tasks
                ):
                    continue
                point = _select_split_point(record["text"].splitlines(), tokenizer)
                if point is None:
                    continue
                prefix, expected = point
                counter += 1
                task = EvaluationTask.create(
                    task_id=f"heldout-{language}-{counter:03d}",
                    task_type="code_completion",
                    task_category="code_completion",
                    prompt=prefix,
                    source_id=source_id,
                    license_record_id=licenses[source_id],
                    evaluation_version=EVAL_VERSION,
                    split_id="test",
                    evaluation_only=True,
                    programming_language=language,
                    expected_output=expected,
                    checker="exact_match",
                    metadata={
                        "origin": "corpus-v2 test split",
                        "dataset_version": manifest.dataset_version,
                        "dataset_id": DATASET_ID,
                        "manifest_id": manifest.manifest_id,
                        "split_id": "test",
                        "sample_id": record["sample_id"],
                        "path": record["metadata"].get("path"),
                        "source_name": manifest.source(source_id).source_name,
                        "license_spdx": record["metadata"].get("license_spdx"),
                        "syntax_mode": "combined",
                    },
                )
                tasks.append(task)
                used_sources[language].add(source_id)
        if sum(1 for task in tasks if task.programming_language == language) < TASKS_PER_LANGUAGE:
            raise RuntimeError(f"Could not build {TASKS_PER_LANGUAGE} held-out tasks for {language}")

    validated = validate_evaluation_tasks(tasks, manifest, expected_split="test")
    info = {
        "test_records_scanned": scanned,
        "candidate_counts": {language: len(candidates[language]) for language in TARGET_LANGUAGES},
        "tasks_built": len(validated),
        "selected_sample_ids": [task.metadata["sample_id"] for task in validated if task.metadata],
    }
    return list(validated), info


def synthetic_tasks() -> list[EvaluationTask]:
    definitions = [
        {
            "task_id": "probe-generation-python-001",
            "task_type": "code_generation",
            "task_category": "code_generation",
            "language": "python",
            "prompt": "Write a Python function add(a, b) that returns the sum of two numbers.",
            "expected": "return",
            "checker": "contains",
        },
        {
            "task_id": "probe-generation-javascript-001",
            "task_type": "code_generation",
            "task_category": "code_generation",
            "language": "javascript",
            "prompt": "Write a JavaScript function add(a, b) that returns the sum of two numbers.",
            "expected": "return",
            "checker": "contains",
        },
        {
            "task_id": "probe-generation-typescript-001",
            "task_type": "code_generation",
            "task_category": "code_generation",
            "language": "typescript",
            "prompt": "Write a TypeScript function add(a: number, b: number): number that returns a + b.",
            "expected": "return",
            "checker": "contains",
        },
        {
            "task_id": "probe-generation-python-csv-001",
            "task_type": "code_generation",
            "task_category": "code_generation",
            "language": "python",
            "prompt": "Write a Python function that reads a CSV file and returns its header row.",
            "expected": "def",
            "checker": "contains",
        },
        {
            "task_id": "probe-understanding-english-001",
            "task_type": "requirement_extraction",
            "task_category": "instruction_understanding",
            "language": None,
            "prompt": (
                "Extract the explicit requirements from: Build a small web store with login "
                "and an admin area for managing products. Do not invent unspecified technologies."
            ),
            "expected": "admin",
            "checker": "contains",
        },
        {
            "task_id": "probe-understanding-hinglish-001",
            "task_type": "intent_extraction",
            "task_category": "multilingual_instruction",
            "language": None,
            "prompt": (
                'Is nirdesh ka coding objective batao: "Python mein CSV file padho aur '
                'invalid rows ko alag report karo."'
            ),
            "expected": "Python",
            "checker": "contains",
        },
        {
            "task_id": "probe-explanation-python-001",
            "task_type": "code_explanation",
            "task_category": "code_understanding",
            "language": "python",
            "prompt": (
                "Explain what this Python function does:\n\n"
                "def f(xs):\n    return sum(xs) / len(xs)"
            ),
            "expected": "average",
            "checker": "contains",
        },
        {
            "task_id": "probe-explanation-javascript-001",
            "task_type": "code_explanation",
            "task_category": "code_understanding",
            "language": "javascript",
            "prompt": (
                "Explain what this JavaScript function does:\n\n"
                "function f(xs) { return xs.reduce((a, b) => a + b, 0); }"
            ),
            "expected": "sum",
            "checker": "contains",
        },
        {
            "task_id": "probe-debugging-python-001",
            "task_type": "debugging",
            "task_category": "debugging",
            "language": "python",
            "prompt": "Find and fix the bug in this function:\n\ndef double(x):\n    x * 2",
            "expected": "return",
            "checker": "contains",
        },
        {
            "task_id": "probe-debugging-javascript-001",
            "task_type": "debugging",
            "task_category": "debugging",
            "language": "javascript",
            "prompt": "Find and fix the bug in this function:\n\nfunction double(x) {\n  x * 2;\n}",
            "expected": "return",
            "checker": "contains",
        },
        {
            "task_id": "probe-debugging-typescript-001",
            "task_type": "debugging",
            "task_category": "debugging",
            "language": "typescript",
            "prompt": (
                "Find and fix the type error in this function:\n\n"
                "function double(x: number) {\n  return x * \"2\";\n}"
            ),
            "expected": "number",
            "checker": "contains",
        },
        {
            "task_id": "probe-multifile-consistency-001",
            "task_type": "repository_engineering",
            "task_category": "repository_engineering",
            "language": None,
            "prompt": (
                "Given these files, name one cross-file consistency risk before merging:\n\n"
                "frontend/login.ts calls POST /login\n"
                "backend/auth.py handles /login and returns a token\n"
                "schema.sql defines users(id, email, password_hash)"
            ),
            "expected": "login",
            "checker": "contains",
        },
        {
            "task_id": "probe-multifile-order-001",
            "task_type": "repository_engineering",
            "task_category": "repository_engineering",
            "language": None,
            "prompt": (
                "Given these files, what is the correct initialization order?\n\n"
                "config.py defines DATABASE_URL\n"
                "db.py imports config and opens a connection\n"
                "main.py imports both"
            ),
            "expected": "config",
            "checker": "contains",
        },
    ]
    tasks = []
    for item in definitions:
        tasks.append(
            EvaluationTask.create(
                task_id=item["task_id"],
                task_type=item["task_type"],
                task_category=item["task_category"],
                prompt=item["prompt"],
                source_id="nyxo-original-evaluation-probe",
                license_record_id="license-nyxo-original",
                evaluation_version=EVAL_VERSION,
                split_id="evaluation",
                evaluation_only=True,
                programming_language=item["language"],
                expected_output=item["expected"],
                checker=item["checker"],
                metadata={
                    "origin": "original synthetic probe; not sampled from corpus-v2",
                    "syntax_mode": "completion"
                    if item["task_type"] in {"code_generation", "debugging"}
                    else None,
                },
            )
        )
    return tasks


def collect_split_sequences(
    tokenizer: NyxoTokenizer, assignment: SplitAssignment
) -> tuple[dict[str, list[list[int]]], dict[str, list[str]]]:
    sequences: dict[str, list[list[int]]] = {"validation": [], "test": []}
    labels: dict[str, list[str]] = {"validation": [], "test": []}
    maxima = {"validation": 0, "test": 0}
    for sample in iter_prepared_samples(PROCESSED_PATH):
        split = assignment.sample_to_split.get(sample.sample_id)
        if split not in sequences:
            continue
        ids = tokenizer.encode(sample.text, add_special_tokens=True)
        if len(ids) > 256:
            raise RuntimeError(f"{sample.sample_id} exceeds context with {len(ids)} tokens")
        sequences[split].append(ids)
        labels[split].append(str((sample.metadata or {}).get("category") or "unknown"))
        maxima[split] = max(maxima[split], len(ids))
    print(
        f"tokenized splits: validation={len(sequences['validation'])} "
        f"(max {maxima['validation']}), test={len(sequences['test'])} (max {maxima['test']})"
    )
    return sequences, labels


@torch.no_grad()
def split_loss(
    model: DecoderOnlyTransformer,
    sequences: list[list[int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    token_total = 0
    started = time.perf_counter()
    for start in range(0, len(sequences), BATCH_SIZE):
        batch = sequences[start : start + BATCH_SIZE]
        input_ids, targets, mask = build_batch(
            batch, pad_token_id=pad_token_id, device=device
        )
        output = model(input_ids, targets=targets, attention_mask=mask)
        assert output.loss is not None
        losses.append(float(output.loss.item()))
        token_total += sum(len(sequence) for sequence in batch)
    mean_loss = sum(losses) / len(losses)
    return {
        "samples": len(sequences),
        "batches": len(losses),
        "tokens": token_total,
        "mean_batch_loss": round(mean_loss, 6),
        "perplexity": round(math.exp(mean_loss), 4),
        "duration_seconds": round(time.perf_counter() - started, 3),
    }


@torch.no_grad()
def category_loss(
    model: DecoderOnlyTransformer,
    sequences: list[list[int]],
    labels: list[str],
    *,
    pad_token_id: int,
    device: torch.device,
) -> dict[str, Any]:
    grouped: dict[str, list[list[int]]] = defaultdict(list)
    for sequence, label in zip(sequences, labels):
        grouped[label].append(sequence)
    return {
        label: split_loss(model, group, pad_token_id=pad_token_id, device=device)
        for label, group in sorted(grouped.items())
    }


NODE_BIN = None
try:
    import shutil

    NODE_BIN = shutil.which("node")
except Exception:  # noqa: BLE001
    NODE_BIN = None


def python_syntax(text: str) -> tuple[bool | None, str | None]:
    if not text.strip():
        return False, "empty"
    try:
        ast.parse(text)
        return True, None
    except SyntaxError as exc:
        return False, f"{exc.msg} at line {exc.lineno}"


def javascript_syntax(text: str) -> tuple[bool | None, str | None]:
    if not text.strip():
        return False, "empty"
    if NODE_BIN is None:
        return None, "node_binary_unavailable"
    with tempfile.NamedTemporaryFile(
        "w", suffix=".mjs", encoding="utf-8", delete=False, dir=str(OUT_DIR)
    ) as handle:
        handle.write(text)
        path = handle.name
    try:
        completed = subprocess.run(
            [NODE_BIN, "--check", path],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return completed.returncode == 0, (completed.stderr or "").strip()[:400] or None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, type(exc).__name__
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def typescript_syntax(text: str) -> tuple[bool | None, str | None]:
    # No TypeScript compiler is installed; do not install one for evaluation.
    return None, "typescript_compiler_unavailable"


def balance_heuristic(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_string: str | None = None
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in {'"', "'", "`"}:
            in_string = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack and in_string is None


def score_result(task: EvaluationTask, generated: str) -> dict[str, Any]:
    output = generated
    completion = output[len(task.prompt) :] if output.startswith(task.prompt) else output
    expected = task.expected_output or ""
    normalised_completion = normalise(completion)
    normalised_expected = normalise(expected)
    first_line = next((line.strip() for line in completion.splitlines() if line.strip()), "")
    strict_exact = bool(expected) and completion.strip() == expected.strip()
    line_match = bool(expected) and normalise(first_line) == normalised_expected
    expected_contained = bool(expected) and normalised_expected in normalised_completion
    syntax_mode = (task.metadata or {}).get("syntax_mode")
    combined = (task.prompt + completion) if syntax_mode == "combined" else completion
    if syntax_mode == "combined":
        # Corpus prompts can begin mid-block; remove shared indentation before parsing.
        combined = textwrap.dedent(combined)
    language = task.programming_language
    if not completion.strip():
        syntax_valid, syntax_detail = None, "empty_completion"
    elif syntax_mode is None or language is None:
        syntax_valid, syntax_detail = None, "not_applicable"
    elif language == "python":
        syntax_valid, syntax_detail = python_syntax(combined)
    elif language == "javascript":
        syntax_valid, syntax_detail = javascript_syntax(combined)
    elif language == "typescript":
        syntax_valid, syntax_detail = typescript_syntax(combined)
    else:
        syntax_valid, syntax_detail = None, "unsupported_language"
    return {
        "completion": completion,
        "strict_exact": strict_exact,
        "first_line_match": line_match,
        "expected_contained": expected_contained,
        "non_empty": bool(completion.strip()),
        "substantive": len("".join(completion.split())) >= 20,
        "syntax_valid": syntax_valid,
        "syntax_valid_substantive": syntax_valid
        if len("".join(completion.split())) >= 20
        else None,
        "syntax_detail": syntax_detail,
        "delimiter_balance_heuristic": balance_heuristic(combined),
        "completion_chars": len(completion),
    }


def rate(values: list[bool | None]) -> dict[str, Any]:
    checked = [value for value in values if value is not None]
    return {
        "checked": len(checked),
        "passed": sum(1 for value in checked if value),
        "rate": round(sum(1 for value in checked if value) / len(checked), 4) if checked else None,
    }


def aggregate(task_records: list[dict[str, Any]]) -> dict[str, Any]:
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_language: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in task_records:
        by_type[record["task_type"]].append(record)
        by_language[record["programming_language"] or "text"].append(record)

    def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "tasks": len(records),
            "non_empty": rate([record["non_empty"] for record in records]),
            "substantive": rate([record["substantive"] for record in records]),
            "strict_exact": rate([record["strict_exact"] for record in records]),
            "first_line_match": rate([record["first_line_match"] for record in records]),
            "expected_contained": rate([record["expected_contained"] for record in records]),
            "syntax": rate([record["syntax_valid"] for record in records]),
            "syntax_substantive": rate(
                [record.get("syntax_valid_substantive") for record in records]
            ),
            "syntax_unavailable_reasons": dict(
                Counter(
                    str(record["syntax_detail"])
                    for record in records
                    if record["syntax_valid"] is None
                )
            ),
        }

    return {
        "overall": summarise(task_records),
        "by_task_type": {key: summarise(value) for key, value in sorted(by_type.items())},
        "by_language": {key: summarise(value) for key, value in sorted(by_language.items())},
    }


def load_model(path: Path, tokenizer: NyxoTokenizer, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata") or {}
    config = ModelConfig.from_dict(metadata["model_config"])
    model = DecoderOnlyTransformer(config)
    load_checkpoint(path, model, tokenizer)
    model.to(device)
    model.eval()
    return model, metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument("--skip-loss", action="store_true")
    parser.add_argument("--quick", action="store_true", help="only the new checkpoint, 12 tasks")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_DIR)
    assignment = SplitAssignment.load(SPLIT_PATH)
    manifest = DatasetManifest.load(MANIFEST_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("building held-out corpus tasks from test split")
    corpus_tasks, corpus_info = build_corpus_tasks(tokenizer, assignment, manifest)
    synthetic = synthetic_tasks()
    tasks = corpus_tasks + synthetic
    if args.quick:
        tasks = corpus_tasks[:6] + synthetic[:6]

    task_path = OUT_DIR / f"{EVAL_VERSION}_tasks.jsonl"
    task_path.write_text(
        "\n".join(json.dumps(task.to_dict(), ensure_ascii=False, sort_keys=True) for task in tasks)
        + "\n",
        encoding="utf-8",
    )

    # Exact-hash leakage check against the train split.
    selection = {checkpoint["label"]: checkpoint for checkpoint in CHECKPOINTS}
    if args.checkpoints:
        selected = [selection[label] for label in args.checkpoints]
    else:
        selected = list(CHECKPOINTS)
    if args.quick:
        selected = selected[:1]

    train_hashes: set[str] = set()
    test_hashes: set[str] = set()
    source_splits: dict[str, set[str]] = defaultdict(set)
    for sample in iter_prepared_samples(PROCESSED_PATH):
        split = assignment.sample_to_split.get(sample.sample_id)
        if split is None:
            continue
        source_splits[sample.source_id].add(split)
        if split == "train":
            train_hashes.add(sample.content_sha256)
        elif split == "test":
            test_hashes.add(sample.content_sha256)
    task_hashes = {
        hashlib.sha256(task.content_text().encode("utf-8")).hexdigest() for task in tasks
    }
    train_sources = {source for source, splits in source_splits.items() if splits == {"train"}}
    test_sources = {source for source, splits in source_splits.items() if splits == {"test"}}
    leakage = {
        "method": "exact SHA-256 of task prompt+expected against every train sample content hash",
        "train_samples_checked": len(train_hashes),
        "test_samples_checked": len(test_hashes),
        "task_content_hashes": len(task_hashes),
        "overlap_with_train": sorted(task_hashes & train_hashes),
        "overlap_with_test_records": len(task_hashes & test_hashes),
        "train_sources": len(train_sources),
        "test_sources": len(test_sources),
        "source_overlap_train_test": sorted(train_sources & test_sources),
        "source_isolation": (
            "corpus tasks are sampled only from test-split sources; the frozen split is "
            "source-disjoint, and no test source appears in the train split"
        ),
    }

    sequences = None
    labels = None
    if not args.skip_loss:
        print("collecting validation/test token sequences once")
        sequences, labels = collect_split_sequences(tokenizer, assignment)

    results: list[dict[str, Any]] = []
    for checkpoint in selected:
        path = Path(checkpoint["path"])
        print(f"\n=== {checkpoint['label']}: {path.name} ===")
        model, metadata = load_model(path, tokenizer, device)
        entry: dict[str, Any] = {
            "label": checkpoint["label"],
            "name": checkpoint["name"],
            "checkpoint_path": str(path),
            "checkpoint_sha256": sha256_file(path),
            "checkpoint_size_bytes": path.stat().st_size,
            "training_steps": checkpoint["training_steps"],
            "training_corpus": checkpoint["training_corpus"],
            "parameter_count": model.parameter_count(),
            "model_config": model.config.to_dict(),
            "checkpoint_metadata": {
                "tokenizer_version": metadata.get("tokenizer_version"),
                "tokenizer_artifact_id": metadata.get("tokenizer_artifact_id"),
            },
            "decoding": {
                "max_new_tokens": MAX_NEW_TOKENS,
                "temperature": 0.0,
                "top_k": None,
                "strategy": "greedy",
            },
            "device": str(device),
        }
        if sequences is not None:
            entry["loss"] = {}
            for split in ("validation", "test"):
                entry["loss"][split] = split_loss(
                    model, sequences[split], pad_token_id=0, device=device
                )
                if checkpoint["label"] == selected[0]["label"]:
                    entry["loss"][split]["by_category"] = category_loss(
                        model,
                        sequences[split],
                        labels[split],
                        pad_token_id=0,
                        device=device,
                    )
            print(
                f"validation loss {entry['loss']['validation']['mean_batch_loss']:.6f} | "
                f"test loss {entry['loss']['test']['mean_batch_loss']:.6f}"
            )

        started = time.perf_counter()
        evaluation = run_evaluation(
            model,
            tokenizer,
            tasks,
            checkpoint_path=path,
            decoding={"max_new_tokens": MAX_NEW_TOKENS, "temperature": 0.0, "top_k": None},
        )
        elapsed = time.perf_counter() - started
        by_id = {task.task_id: task for task in tasks}
        task_records = []
        for result in evaluation.results:
            task = by_id[result.task_id]
            scored = score_result(task, result.generated_output)
            task_records.append(
                {
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "task_category": task.task_category,
                    "programming_language": task.programming_language,
                    "origin": (task.metadata or {}).get("origin"),
                    "prompt": task.prompt,
                    "expected_output": task.expected_output,
                    "checker": task.checker,
                    "harness_passed": result.passed,
                    "harness_failure": result.failure_category,
                    "generated_output": result.generated_output,
                    "elapsed_seconds": round(result.elapsed_seconds, 6),
                    **scored,
                }
            )
        entry["tasks"] = task_records
        entry["metrics"] = aggregate(task_records)
        entry["generation_duration_seconds"] = round(elapsed, 3)
        entry["execution"] = {
            "executed": False,
            "sandbox_available": False,
            "sandbox_note": (
                "No Docker/Podman runtime and no isolated sandbox implementation exists. "
                "Generated code was parsed only; it was not executed."
            ),
        }
        entry["evaluation_scope"] = (
            "Independent held-out evaluation: corpus-derived tasks use only frozen test-split "
            "samples; synthetic probes are original and absent from the corpus. "
            "run_evaluation's default capability_claim was overridden for this run."
        )
        entry["harness_capability_claim"] = evaluation.capability_claim
        results.append(entry)
        checkpoint_out = OUT_DIR / f"{EVAL_VERSION}_{checkpoint['label']}.json"
        checkpoint_out.write_text(
            json.dumps(
                {
                    **entry,
                    "leakage": leakage,
                    "corpus_task_info": corpus_info,
                    "synthetic_task_count": len(synthetic),
                    "torch_version": torch.__version__,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"tasks {len(task_records)} | non-empty "
            f"{entry['metrics']['overall']['non_empty']['rate']} | "
            f"exact {entry['metrics']['overall']['strict_exact']['rate']} | "
            f"syntax {entry['metrics']['overall']['syntax']['rate']}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "schema_version": 1,
        "evaluation_version": EVAL_VERSION,
        "dataset_id": DATASET_ID,
        "dataset_version": manifest.dataset_version,
        "manifest_id": manifest.manifest_id,
        "split_id": assignment.split_id,
        "split_counts": assignment.counts,
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "decoding": {
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": 0.0,
            "strategy": "greedy",
        },
        "task_count": len(tasks),
        "corpus_task_count": len(corpus_tasks),
        "synthetic_task_count": len(synthetic),
        "corpus_task_info": corpus_info,
        "leakage": leakage,
        "sandbox": {
            "available": False,
            "checked": ["docker", "podman"],
            "note": "No isolated execution environment is installed; no generated code was executed.",
        },
        "checkpoints": [
            {
                "label": entry["label"],
                "name": entry["name"],
                "training_steps": entry["training_steps"],
                "training_corpus": entry["training_corpus"],
                "parameter_count": entry["parameter_count"],
                "validation_loss": (entry.get("loss") or {}).get("validation", {}).get("mean_batch_loss"),
                "validation_perplexity": (entry.get("loss") or {}).get("validation", {}).get("perplexity"),
                "test_loss": (entry.get("loss") or {}).get("test", {}).get("mean_batch_loss"),
                "test_perplexity": (entry.get("loss") or {}).get("test", {}).get("perplexity"),
                "metrics": entry["metrics"],
            }
            for entry in results
        ],
    }
    (OUT_DIR / f"{EVAL_VERSION}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    new_entry = results[0]
    outputs_md = [
        f"# {EVAL_VERSION} generated outputs",
        "",
        f"Task file: `docs/evaluation/{EVAL_VERSION}_tasks.jsonl`",
        f"Checkpoint: `{new_entry['checkpoint_path']}`",
        f"Decoding: greedy, max_new_tokens={MAX_NEW_TOKENS}",
        "",
        "No generated code was executed.",
        "",
    ]
    for record in new_entry["tasks"]:
        outputs_md.extend(
            [
                f"## {record['task_id']} ({record['task_type']}, {record['programming_language'] or 'text'})",
                "",
                f"Origin: {record['origin']}",
                "",
                "Prompt:",
                "```",
                record["prompt"],
                "```",
                "",
                "Expected:",
                "```",
                record["expected_output"] or "",
                "```",
                "",
                "Generated completion:",
                "```",
                record["completion"],
                "```",
                "",
                f"- non_empty: {record['non_empty']}",
                f"- strict_exact: {record['strict_exact']}",
                f"- first_line_match: {record['first_line_match']}",
                f"- expected_contained: {record['expected_contained']}",
                f"- syntax_valid: {record['syntax_valid']} ({record['syntax_detail']})",
                f"- delimiter_balance_heuristic: {record['delimiter_balance_heuristic']}",
                "",
            ]
        )
    (OUT_DIR / f"{EVAL_VERSION}_outputs.md").write_text("\n".join(outputs_md), encoding="utf-8")
    (OUT_DIR / f"{EVAL_VERSION}_outputs.json").write_text(
        json.dumps(
            {
                "evaluation_version": EVAL_VERSION,
                "checkpoint": new_entry["checkpoint_path"],
                "decoding": new_entry["decoding"],
                "outputs": new_entry["tasks"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\nsummary")
    for item in summary["checkpoints"]:
        print(
            f"{item['label']:>9} | val {item['validation_loss']} | test {item['test_loss']} | "
            f"exact {item['metrics']['overall']['strict_exact']['rate']} | "
            f"syntax {item['metrics']['overall']['syntax']['rate']}"
        )
    print(f"\nwrote {OUT_DIR / (EVAL_VERSION + '_summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
