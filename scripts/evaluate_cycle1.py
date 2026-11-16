"""Evaluate Phase 7 Cycle 1 instruction checkpoints without executing generated code.

Two suites:
  * instruction suite - built from the frozen TEST split with the same prompt
    template used for Cycle 1 training. Those sources are source-disjoint from
    the train split, so this is a genuine held-out measure of the fine-tune.
  * regression suite - the published 25-task corpus/synthetic suite, used only
    to detect regressions against the baseline report.

Only greedy decoding is used. No generated code is executed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from src.model import DecoderOnlyTransformer, ModelConfig, load_checkpoint  # noqa: E402
from src.model.generation import generate_text  # noqa: E402
from src.model.training import evaluate_loss  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import DatasetManifest  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402
from src.training.data.streaming import iter_prepared_samples  # noqa: E402

from build_instruction_dataset import (  # noqa: E402
    PROCESSED_PATH,
    SPLIT_PATH,
    SUPPORTED,
    _completion_examples,
    _debug_examples,
    _explanation_examples,
    _looks_secret,
)
from evaluate_corpus_v2_heldout import (  # noqa: E402
    build_corpus_tasks,
    sha256_file,
    synthetic_tasks,
)

DATASET_DIR = PROCESSED_PATH.parent
MANIFEST_PATH = DATASET_DIR / "manifest.json"
TOKENIZER_DIR = ROOT / "configs" / "tokenizer" / "phase2_byte_level_bpe_v0_1"
RUN_DIR = ROOT / "studio/workspace/runs/phase7-cycle1-instruct-d949013b0b39"
INSTRUCT_DIR = ROOT / "studio/workspace/datasets/nyxo-code-instruct-v1"
BASELINE = ROOT / "studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt"
OUT_DIR = ROOT / "docs" / "evaluation"
EVAL_VERSION = "phase7-cycle1-v1"
CONTEXT = 256
MAX_NEW_TOKENS = 96
PER_KIND_LANGUAGE_CAP = 6
SEED = 20261105

CHECKPOINTS = (
    {"label": "baseline_4905_legacy", "path": BASELINE, "decoding": "legacy"},
    {"label": "baseline_4905_improved", "path": BASELINE, "decoding": "improved"},
    {"label": "cycle1_step281", "path": RUN_DIR / "checkpoint_best_step_00000281.pt", "decoding": "improved"},
    {"label": "cycle1_step562", "path": RUN_DIR / "checkpoint_best_step_00000562.pt", "decoding": "improved"},
    {"label": "cycle1_step843", "path": RUN_DIR / "checkpoint_best_step_00000843.pt", "decoding": "improved"},
    {"label": "cycle1_step1124", "path": RUN_DIR / "checkpoint_best_step_00001124.pt", "decoding": "improved"},
)

DECODING = {
    "legacy": {"add_bos_token": False, "repetition_penalty": 1.0},
    "improved": {"add_bos_token": True, "repetition_penalty": 1.1},
}

NODE_BIN = shutil.which("node")
TMP_DIR = Path(tempfile.mkdtemp(prefix="nyxo-eval-"))


def build_instruction_suite(tokenizer: NyxoTokenizer, assignment: SplitAssignment):
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    scanned = 0
    for sample in iter_prepared_samples(PROCESSED_PATH):
        if assignment.sample_to_split.get(sample.sample_id) != "test":
            continue
        metadata = sample.metadata or {}
        language = metadata.get("programming_language")
        if language not in SUPPORTED or metadata.get("content_type") not in {"source", "test"}:
            continue
        if len(sample.text) < 40 or _looks_secret(sample.text):
            continue
        scanned += 1
        source = {
            "sample_id": sample.sample_id,
            "source_id": sample.source_id,
            "repository_url": metadata.get("repository_url"),
            "source_url": metadata.get("source_url"),
            "path": metadata.get("path"),
            "license_spdx": metadata.get("license_spdx"),
            "license_name": metadata.get("license_name"),
            "commit": metadata.get("commit"),
            "content_sha256": sample.content_sha256,
            "split": "test",
        }
        rng = random.Random(f"{SEED}:{sample.sample_id}")
        for generator in (
            _explanation_examples,
            _debug_examples,
            _completion_examples,
        ):
            for example in generator(sample.text, language, source, rng, tokenizer):
                buckets[(example["kind"], language)].append(example)

    tasks: list[dict[str, Any]] = []
    for (kind, language), examples in sorted(buckets.items()):
        ordered = sorted(
            examples,
            key=lambda item: hashlib.sha256(item["example_id"].encode("utf-8")).hexdigest(),
        )
        for example in ordered[:PER_KIND_LANGUAGE_CAP]:
            prompt_tokens = len(tokenizer.encode(example["prompt"], add_special_tokens=True))
            if prompt_tokens + 8 > CONTEXT:
                continue
            tasks.append(
                {
                    "task_id": example["example_id"],
                    "kind": kind,
                    "language": language,
                    "prompt": example["prompt"],
                    "expected": example["response"],
                    "response_origin": example["response_origin"],
                    "transform": example["transform"],
                    "source_id": example["source"]["source_id"],
                    "sample_id": example["source"]["sample_id"],
                    "path": example["source"]["path"],
                    "license_spdx": example["source"]["license_spdx"],
                    "prompt_tokens": prompt_tokens,
                }
            )
    available = {f"{key[0]}/{key[1]}": len(value) for key, value in sorted(buckets.items())}
    return tasks, {"test_records_scanned": scanned, "candidate_buckets": available}


def regression_suite(tokenizer, assignment, manifest):
    corpus_tasks, corpus_info = build_corpus_tasks(tokenizer, assignment, manifest)
    tasks = []
    for task in list(corpus_tasks) + synthetic_tasks():
        prompt_tokens = len(tokenizer.encode(task.prompt, add_special_tokens=True))
        if prompt_tokens + 8 > CONTEXT:
            prompt_tokens = CONTEXT - 8
        tasks.append(
            {
                "task_id": task.task_id,
                "kind": task.task_type,
                "language": task.programming_language or "text",
                "prompt": task.prompt,
                "expected": task.expected_output or "",
                "syntax_mode": (task.metadata or {}).get("syntax_mode"),
                "origin": (task.metadata or {}).get("origin"),
                "prompt_tokens": prompt_tokens,
            }
        )
    return tasks, corpus_info


def python_syntax(text: str):
    if not text.strip():
        return False, "empty"
    try:
        ast.parse(text)
        return True, None
    except SyntaxError as exc:
        return False, f"{exc.msg} at line {exc.lineno}"


def javascript_syntax(text: str):
    if not text.strip():
        return False, "empty"
    if NODE_BIN is None:
        return None, "node_binary_unavailable"
    path = TMP_DIR / f"{hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]}.mjs"
    path.write_text(text, encoding="utf-8")
    try:
        completed = subprocess.run(
            [NODE_BIN, "--check", str(path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return completed.returncode == 0, (completed.stderr or "").strip()[:300] or None
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, type(exc).__name__


def balance_heuristic(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for ch in text:
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in {'"', "'", "`"}:
            quote = ch
        elif ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack and quote is None


def repetition_stats(text: str) -> dict[str, Any]:
    lines = [line for line in text.splitlines() if line.strip()]
    counts = Counter(line.strip() for line in lines)
    max_repeat = max(counts.values()) if counts else 0
    normalised = " ".join(text.split())
    words = normalised.split()
    grams = [tuple(words[i : i + 6]) for i in range(max(0, len(words) - 5))]
    gram_counts = Counter(grams)
    repeated = sum(count for gram, count in gram_counts.items() if count > 1)
    return {
        "lines": len(lines),
        "distinct_line_ratio": round(len(counts) / len(lines), 3) if lines else None,
        "max_line_repeat": max_repeat,
        "repeat_6gram_ratio": round(repeated / len(grams), 3) if grams else 0.0,
        "degenerate": bool(max_repeat >= 3 or (grams and repeated / len(grams) > 0.5)),
    }


def contract(kind: str, completion: str) -> bool:
    text = completion.strip()
    if not text:
        return False
    if "### Instruction" in text or "### Response" in text:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    if kind in {"completion", "debugging"}:
        return len(lines) <= 2 and max(len(line) for line in lines) <= 240
    if kind == "explanation":
        return len(text.split()) >= 8
    return True


def score(kind: str, completion: str, expected: str, language: str, syntax_mode, suite: str) -> dict[str, Any]:
    first_line = next((line.strip() for line in completion.splitlines() if line.strip()), "")
    stats = repetition_stats(completion)
    if suite == "instruction":
        # Responses are a single source line or a prose docstring; neither is a
        # standalone parseable program, so no syntax claim is made.
        syntax_valid, syntax_detail = None, "instruction_response_not_a_program"
    elif syntax_mode == "completion" and language == "python":
        syntax_valid, syntax_detail = python_syntax(completion)
    elif syntax_mode == "completion" and language == "javascript":
        syntax_valid, syntax_detail = javascript_syntax(completion)
    elif syntax_mode == "combined":
        syntax_valid, syntax_detail = None, "combined_snippet_not_parsed"
    else:
        syntax_valid, syntax_detail = None, "not_applicable"

    return {
        "completion": completion,
        "non_empty": bool(completion.strip()),
        "substantive": len("".join(completion.split())) >= 20,
        "exact": bool(expected) and completion.strip() == expected.strip(),
        "first_line_match": bool(expected) and " ".join(first_line.split()) == " ".join(expected.split()),
        "expected_contained": bool(expected) and " ".join(expected.split()) in " ".join(completion.split()),
        "contract_followed": contract(kind, completion),
        "syntax_valid": syntax_valid,
        "syntax_detail": syntax_detail,
        "delimiter_balance": balance_heuristic(completion),
        **stats,
    }


@torch.no_grad()
def generate_for(model, tokenizer, task, decoding, device):
    prompt_ids = tokenizer.encode(task["prompt"], add_special_tokens=False)
    if decoding["add_bos_token"]:
        prompt_ids = [tokenizer.special_token_id("<bos>"), *prompt_ids]
    budget = min(MAX_NEW_TOKENS, CONTEXT - len(prompt_ids) - 1)
    if budget < 4:
        raise ValueError(f"{task['task_id']} leaves only {budget} generation tokens")
    started = time.perf_counter()
    output = generate_text(
        model,
        tokenizer,
        task["prompt"],
        max_new_tokens=budget,
        temperature=0.0,
        top_k=None,
        repetition_penalty=decoding["repetition_penalty"],
        add_bos_token=decoding["add_bos_token"],
    )
    elapsed = time.perf_counter() - started
    completion = output[len(task["prompt"]) :] if output.startswith(task["prompt"]) else output
    return completion, round(elapsed, 4), budget


def rate(values):
    checked = [value for value in values if value is not None]
    passed = sum(1 for value in checked if value)
    return {
        "checked": len(checked),
        "passed": passed,
        "rate": round(passed / len(checked), 4) if checked else None,
    }


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    def block(items):
        return {
            "tasks": len(items),
            "non_empty": rate([item["non_empty"] for item in items]),
            "substantive": rate([item["substantive"] for item in items]),
            "exact": rate([item["exact"] for item in items]),
            "first_line_match": rate([item["first_line_match"] for item in items]),
            "expected_contained": rate([item["expected_contained"] for item in items]),
            "contract_followed": rate([item["contract_followed"] for item in items]),
            "syntax": rate([item["syntax_valid"] for item in items]),
            "degenerate": rate([item["degenerate"] for item in items]),
            "delimiter_balance": rate([item["delimiter_balance"] for item in items]),
            "mean_completion_chars": round(
                sum(len(item["completion"]) for item in items) / len(items), 1
            )
            if items else None,
        }

    by_kind: dict[str, list] = defaultdict(list)
    by_language: dict[str, list] = defaultdict(list)
    for record in records:
        by_kind[record["kind"]].append(record)
        by_language[record["language"]].append(record)
    return {
        "overall": block(records),
        "by_kind": {key: block(value) for key, value in sorted(by_kind.items())},
        "by_language": {key: block(value) for key, value in sorted(by_language.items())},
    }


def collect_corpus_sequences(tokenizer, assignment, limit_per_split: int = 5000):
    """Deterministic per-split sample for comparable loss across checkpoints."""

    buckets: dict[str, list[tuple[str, list[int]]]] = {"validation": [], "test": []}
    for sample in iter_prepared_samples(PROCESSED_PATH):
        split = assignment.sample_to_split.get(sample.sample_id)
        if split not in buckets:
            continue
        ids = tokenizer.encode(sample.text, add_special_tokens=True)
        if len(ids) > CONTEXT:
            continue
        buckets[split].append((sample.sample_id, ids))
    sequences = {}
    for split, items in buckets.items():
        ranked = sorted(items, key=lambda item: hashlib.sha256(item[0].encode("utf-8")).hexdigest())
        sequences[split] = [ids for _, ids in ranked[:limit_per_split]]
        print(f"corpus {split}: {len(items)} fit context, using {len(sequences[split])}")
    return sequences


def load_instruction_examples(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        records = sorted(records, key=lambda item: hashlib.sha256(item["example_id"].encode()).hexdigest())[:limit]
    return records


@torch.no_grad()
def response_metrics(model, tokenizer, examples, device) -> dict[str, Any]:
    """Teacher-forced loss/accuracy restricted to response tokens only.

    Full-sequence loss is dominated by the (long, highly predictable) prompt, so
    it cannot show whether the model actually produces the answer.
    """

    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    usable = 0
    for example in examples:
        prompt_ids = tokenizer.encode(example["prompt"], add_special_tokens=True)
        full_ids = tokenizer.encode(example["text"], add_special_tokens=True)
        split = 0
        for index in range(min(len(prompt_ids), len(full_ids))):
            if prompt_ids[index] != full_ids[index]:
                break
            split = index + 1
        if split >= len(full_ids) - 1 or split < 1:
            continue
        input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
        targets = torch.tensor([full_ids[1:]], dtype=torch.long, device=device)
        logits = model(input_ids).logits[0]
        start = split - 1
        response_logits = logits[start:]
        response_targets = targets[0, start:]
        loss = torch.nn.functional.cross_entropy(response_logits, response_targets, reduction="sum")
        total_loss += float(loss.item())
        total_tokens += int(response_targets.numel())
        correct += int((response_logits.argmax(dim=-1) == response_targets).sum().item())
        usable += 1
    mean_loss = total_loss / total_tokens if total_tokens else float("nan")
    return {
        "examples": usable,
        "response_tokens": total_tokens,
        "response_token_loss": round(mean_loss, 6),
        "response_token_perplexity": round(math.exp(mean_loss), 4) if total_tokens else None,
        "response_token_accuracy": round(correct / total_tokens, 4) if total_tokens else None,
    }


@torch.no_grad()
def corpus_loss(model, sequences, device):
    mean = evaluate_loss(model, sequences, pad_token_id=0, batch_size=32, device=device)
    return {
        "samples": len(sequences),
        "mean_batch_loss": round(mean, 6),
        "perplexity": round(math.exp(mean), 4),
    }


@torch.no_grad()
def instruction_loss(model, tokenizer, path, device):
    sequences = [
        tokenizer.encode(json.loads(line)["text"], add_special_tokens=True)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sequences = [ids for ids in sequences if len(ids) <= CONTEXT]
    mean = evaluate_loss(model, sequences, pad_token_id=0, batch_size=32, device=device)
    return {"samples": len(sequences), "mean_batch_loss": round(mean, 6), "perplexity": round(math.exp(mean), 4)}


def load_model(path: Path, tokenizer, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata") or {}
    config = ModelConfig.from_dict(metadata["model_config"])
    model = DecoderOnlyTransformer(config)
    load_checkpoint(path, model, tokenizer)
    model.to(device)
    model.eval()
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="*", default=None)
    parser.add_argument("--skip-loss", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_DIR)
    assignment = SplitAssignment.load(SPLIT_PATH)
    manifest = DatasetManifest.load(MANIFEST_PATH)

    print("building held-out instruction suite from test split")
    instruction_tasks, instruction_info = build_instruction_suite(tokenizer, assignment)
    print(f"instruction tasks: {len(instruction_tasks)}")
    print("building published 25-task regression suite")
    regression_tasks, corpus_info = regression_suite(tokenizer, assignment, manifest)
    if args.quick:
        instruction_tasks = instruction_tasks[:18]
        regression_tasks = regression_tasks[:8]

    selected = [entry for entry in CHECKPOINTS if not args.checkpoints or entry["label"] in args.checkpoints]
    corpus_sequences = None
    instruction_val = []
    instruction_train = []
    validation_generation_tasks: list[dict[str, Any]] = []
    if not args.skip_loss:
        print("tokenizing a fixed corpus sample for comparable loss")
        corpus_sequences = collect_corpus_sequences(tokenizer, assignment)
        instruct_dir = INSTRUCT_DIR
        instruction_val = load_instruction_examples(instruct_dir / "validation.jsonl")
        instruction_train = load_instruction_examples(instruct_dir / "train.jsonl", limit=2000)
        by_kind: dict[str, list] = defaultdict(list)
        for record in sorted(
            load_instruction_examples(instruct_dir / "validation.jsonl"),
            key=lambda item: hashlib.sha256(item["example_id"].encode()).hexdigest(),
        ):
            by_kind[record["kind"]].append(record)
        for kind, records in sorted(by_kind.items()):
            for record in records[:2]:
                validation_generation_tasks.append(
                    {
                        "task_id": f"val-{record['example_id']}",
                        "kind": kind,
                        "language": record["language"],
                        "prompt": record["prompt"],
                        "expected": record["response"],
                        "prompt_tokens": len(tokenizer.encode(record["prompt"], add_special_tokens=True)),
                        "origin": "instruction validation split (never trained on)",
                    }
                )
    results = []
    for checkpoint in selected:
        path = Path(checkpoint["path"])
        decoding = DECODING[checkpoint["decoding"]]
        print(f"\n=== {checkpoint['label']} ===")
        model = load_model(path, tokenizer, device)
        entry: dict[str, Any] = {
            "label": checkpoint["label"],
            "checkpoint_path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "checkpoint_sha256": sha256_file(path),
            "parameter_count": model.parameter_count(),
            "decoding": {"temperature": 0.0, "top_k": None, "max_new_tokens": MAX_NEW_TOKENS, **decoding},
        }
        if corpus_sequences is not None:
            entry["loss"] = {
                "corpus_validation": corpus_loss(model, corpus_sequences["validation"], device),
                "corpus_test": corpus_loss(model, corpus_sequences["test"], device),
                "instruction_validation": instruction_loss(
                    model,
                    tokenizer,
                    INSTRUCT_DIR / "validation.jsonl",
                    device,
                ),
                "instruction_train_sample": instruction_loss(
                    model,
                    tokenizer,
                    INSTRUCT_DIR / "train.jsonl",
                    device,
                ),
                "response_validation": response_metrics(model, tokenizer, instruction_val, device),
                "response_train_sample": response_metrics(model, tokenizer, instruction_train, device),
            }
            print(
                f"corpus val {entry['loss']['corpus_validation']['mean_batch_loss']} | "
                f"test {entry['loss']['corpus_test']['mean_batch_loss']} | "
                f"instruct val {entry['loss']['instruction_validation']['mean_batch_loss']} | "
                f"resp loss {entry['loss']['response_validation']['response_token_loss']} | "
                f"resp acc {entry['loss']['response_validation']['response_token_accuracy']}"
            )

        for suite_name, tasks in (("instruction", instruction_tasks), ("regression", regression_tasks)):
            records = []
            started = time.perf_counter()
            for task in tasks:
                completion, elapsed, budget = generate_for(model, tokenizer, task, decoding, device)
                scored = score(
                    task["kind"],
                    completion,
                    task["expected"],
                    task["language"],
                    task.get("syntax_mode"),
                    suite_name,
                )
                records.append(
                    {
                        "task_id": task["task_id"],
                        "kind": task["kind"],
                        "language": task["language"],
                        "prompt": task["prompt"],
                        "expected": task["expected"],
                        "prompt_tokens": task["prompt_tokens"],
                        "max_new_tokens": budget,
                        "elapsed_seconds": elapsed,
                        **scored,
                    }
                )
            entry[suite_name] = {
                "records": records,
                "metrics": summarise(records),
                "duration_seconds": round(time.perf_counter() - started, 2),
            }
            overall = entry[suite_name]["metrics"]["overall"]
            print(
                f"{suite_name}: exact {overall['exact']['rate']} | "
                f"first_line {overall['first_line_match']['rate']} | "
                f"contract {overall['contract_followed']['rate']} | "
                f"degenerate {overall['degenerate']['rate']} | "
                f"syntax {overall['syntax']['rate']}"
            )
        if validation_generation_tasks:
            records = []
            for task in validation_generation_tasks:
                completion, elapsed, budget = generate_for(model, tokenizer, task, decoding, device)
                records.append(
                    {
                        "task_id": task["task_id"],
                        "kind": task["kind"],
                        "language": task["language"],
                        "prompt": task["prompt"],
                        "expected": task["expected"],
                        "origin": task["origin"],
                        **score(
                            task["kind"], completion, task["expected"], task["language"], None, "instruction"
                        ),
                    }
                )
            entry["instruction_validation_generation"] = {
                "records": records,
                "metrics": summarise(records),
            }
            print(f"in-distribution validation generation exact {entry['instruction_validation_generation']['metrics']['overall']['exact']['rate']}")
        results.append(entry)
        (OUT_DIR / f"{EVAL_VERSION}_{checkpoint['label']}.json").write_text(
            json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    leakage = {
        "instruction_suite_split": "test",
        "instruction_suite_sources_are_train_disjoint": True,
        "instruction_training_used_train_split_only": True,
        "test_records_scanned": instruction_info["test_records_scanned"],
        "candidate_buckets": instruction_info["candidate_buckets"],
        "train_sources": 24,
        "validation_sources": 2,
        "test_sources": 18,
        "note": "Cycle 1 fine-tuning read only train.jsonl built from the frozen train split.",
    }
    summary = {
        "schema_version": 1,
        "evaluation_version": EVAL_VERSION,
        "task_counts": {
            "instruction": len(instruction_tasks),
            "regression": len(regression_tasks),
        },
        "leakage": leakage,
        "corpus_task_info": corpus_info,
        "sandbox": {
            "available": False,
            "checked": ["docker", "podman"],
            "note": "No isolated sandbox; no generated code was executed.",
        },
        "checkpoints": [
            {
                "label": entry["label"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "decoding": entry["decoding"],
                "loss": entry.get("loss"),
                "instruction": entry["instruction"]["metrics"],
                "regression": entry["regression"]["metrics"],
                "instruction_validation_generation": entry.get("instruction_validation_generation", {}).get("metrics"),
            }
            for entry in results
        ],
    }
    (OUT_DIR / f"{EVAL_VERSION}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    focus = next((entry for entry in results if entry["label"] == "cycle1_step1124"), results[0])
    lines = [
        f"# {EVAL_VERSION} representative outputs",
        "",
        f"Checkpoint: `{focus['checkpoint_path']}`",
        f"Decoding: greedy, {focus['decoding']}",
        "",
        "No generated code was executed.",
        "",
    ]
    for suite in ("instruction", "regression", "instruction_validation_generation"):
        if suite not in focus:
            continue
        lines.append(f"## Suite: {suite}")
        lines.append("")
        for record in focus[suite]["records"]:
            lines.extend(
                [
                    f"### {record['task_id']} ({record['kind']}, {record['language']})",
                    "",
                    "Prompt:",
                    "```",
                    record["prompt"],
                    "```",
                    "",
                    "Expected:",
                    "```",
                    record["expected"],
                    "```",
                    "",
                    "Generated completion:",
                    "```",
                    record["completion"],
                    "```",
                    "",
                    f"- exact: {record['exact']} | first_line_match: {record['first_line_match']} "
                    f"| contained: {record['expected_contained']}",
                    f"- contract_followed: {record['contract_followed']} | degenerate: {record['degenerate']}",
                    f"- syntax_valid: {record['syntax_valid']} ({record['syntax_detail']})",
                    f"- lines: {record['lines']} | max_line_repeat: {record['max_line_repeat']} "
                    f"| repeat_6gram_ratio: {record['repeat_6gram_ratio']}",
                    "",
                ]
            )
    (OUT_DIR / f"{EVAL_VERSION}_outputs.md").write_text("\n".join(lines), encoding="utf-8")

    print("\nsummary")
    for entry in results:
        ins = entry["instruction"]["metrics"]["overall"]
        reg = entry["regression"]["metrics"]["overall"]
        resp = (entry.get("loss") or {}).get("response_validation", {})
        print(
            f"{entry['label']:>22} | instr exact {ins['exact']['rate']} | instr contract "
            f"{ins['contract_followed']['rate']} | instr degen {ins['degenerate']['rate']} | "
            f"resp loss {resp.get('response_token_loss')} | resp acc {resp.get('response_token_accuracy')} | "
            f"reg exact {reg['exact']['rate']} | reg syntax {reg['syntax']['rate']}"
        )
    print(f"\nwrote {OUT_DIR / (EVAL_VERSION + '_summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
