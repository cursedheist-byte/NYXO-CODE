"""Diagnose the Python corpus v4 before training on it.

Read-only checks: boundaries, masking range, syntax, provenance, duplication,
and benchmark contamination. No code is executed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402

DATASET_DIR = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v4"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
OUTPUT = ROOT / "docs/evaluation/phase7_python_corpus_v4_diagnostic.json"
CODE_TASKS = {"pretrain_code", "test_code"}
PROSE_TASKS = {"explanation"}
TEMPLATE_PREFIX = "### Instruction:"
TEMPLATE_SUFFIX = "### Response:\n"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[int], fraction: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def check_split(
    path: Path,
    split_name: str,
    manifest: dict[str, Any],
    tokenizer: NyxoTokenizer,
    *,
    limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    failures: list[str] = []
    counts: Counter = Counter()
    lengths: dict[str, list[int]] = {}
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    for record in records:
        sample_id = record["sample_id"]
        task_type = record["task_type"]
        counts[f"task:{task_type}"] += 1
        counts[f"pool:{record['pool']}"] += 1
        counts[f"origin:{record['origin']}"] += 1
        counts[f"category:{record['category']}"] += 1
        if record.get("language") not in {"python", "en", "hi"}:
            failures.append(f"{sample_id}:language:{record.get('language')}")
        if record["pool"] == "code" and record.get("language") != "python":
            failures.append(f"{sample_id}:code_language:{record.get('language')}")
        text = record["text"]
        prompt = record["prompt"]
        response = record["response"]
        ids = tokenizer.encode(text, add_special_tokens=True)
        lengths.setdefault(task_type, []).append(len(ids))
        context = manifest["context_tokens"]
        if len(ids) < 4 or len(ids) > context:
            failures.append(f"{sample_id}:length:{len(ids)}")
        if ids[0] != bos or ids[-1] != eos:
            failures.append(f"{sample_id}:boundary")
        if ids.count(bos) != 1 or ids.count(eos) != 1:
            failures.append(f"{sample_id}:repeated_special")
        if not text.endswith("\n"):
            failures.append(f"{sample_id}:final_newline")
        if tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) != text:
            failures.append(f"{sample_id}:roundtrip")
        if text != (prompt + response if prompt else response) + "\n":
            failures.append(f"{sample_id}:text_composition")
        if prompt:
            if not text.startswith(prompt):
                failures.append(f"{sample_id}:prompt_prefix")
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            split = 0
            limit_ids = min(len(prompt_ids), len(ids))
            while split < limit_ids and prompt_ids[split] == ids[split]:
                split += 1
            if split < 2 or split >= len(ids) - 1:
                failures.append(f"{sample_id}:mask_range:{split}/{len(ids)}")
        else:
            split = 1
            if record["pool"] != "code":
                failures.append(f"{sample_id}:code_pool_without_prompt")
        if task_type in CODE_TASKS and split != 1:
            failures.append(f"{sample_id}:pretrain_masked")
        if record["pool"] == "instruction":
            if not prompt.startswith(TEMPLATE_PREFIX) or not prompt.endswith(TEMPLATE_SUFFIX):
                failures.append(f"{sample_id}:template_shape")
        response_ast_ok = False
        if task_type not in PROSE_TASKS:
            try:
                ast.parse(response)
                response_ast_ok = True
            except (SyntaxError, ValueError):
                failures.append(f"{sample_id}:response_syntax")
        provenance = record.get("provenance") or {}
        origin = record["origin"]
        if origin in {"sourced", "sourced_external"} and not provenance.get("license_spdx"):
            failures.append(f"{sample_id}:missing_license")
        if origin == "sourced" and provenance.get("source") == "github_repository":
            if not provenance.get("commit") or not provenance.get("repo"):
                failures.append(f"{sample_id}:missing_commit")
        if origin == "generated":
            if provenance.get("executed") is not False:
                failures.append(f"{sample_id}:execution_flag")
            level = record.get("level")
            if not isinstance(level, int) or not 1 <= level <= 6:
                failures.append(f"{sample_id}:level:{level}")
        if record.get("response_tokens", 0) < 6:
            failures.append(f"{sample_id}:response_too_short")
        record["_split"] = split
        record["_response_ast_ok"] = response_ast_ok
    artifact = manifest["artifacts"][f"{split_name}.jsonl"]
    actual = sha256_file(path)
    if actual != artifact["sha256"]:
        failures.append(f"artifact_hash:{actual}")
    return (
        {
            "split": split_name,
            "records_checked": len(records),
            "records_in_manifest": artifact["records"],
            "tokens_in_manifest": artifact["tokens"],
            "sha256": actual,
            "sha256_matches_manifest": actual == artifact["sha256"],
            "counts": dict(counts),
            "token_lengths": {
                name: {
                    "count": len(values),
                    "median": percentile(values, 0.5),
                    "p90": percentile(values, 0.9),
                    "max": max(values),
                }
                for name, values in sorted(lengths.items())
            },
            "failures": failures[:100],
            "failure_count": len(failures),
            "passed": not failures,
        },
        records,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_PATH)
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("context_tokens") != 512:
        raise ValueError("Corpus v4 expects the 512-token context")
    train, train_records = check_split(
        args.dataset_dir / "train.jsonl", "train", manifest, tokenizer, limit=args.limit
    )
    validation, validation_records = check_split(
        args.dataset_dir / "validation.jsonl", "validation", manifest, tokenizer, limit=args.limit
    )

    train_texts = {record["sha256"] for record in train_records}
    shared_text = [record["sample_id"] for record in validation_records if record["sha256"] in train_texts]
    train_ids = {record["sample_id"] for record in train_records}
    validation_ids = {record["sample_id"] for record in validation_records}
    overlap = sorted(train_ids & validation_ids)
    keys = Counter((record["sha256"], record["task_type"]) for record in train_records + validation_records)
    duplicates = [key for key, count in keys.items() if count > 1]

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    benchmark_codes = {" ".join(task["expected"].split()) for task in benchmark["tasks"]}
    dataset_responses = {" ".join(record["response"].split()) for record in train_records + validation_records}
    benchmark_overlap = sorted(benchmark_codes & dataset_responses)

    summary = {
        "dataset_version": manifest["dataset_version"],
        "dataset_id": manifest["dataset_id"],
        "context_tokens": manifest["context_tokens"],
        "checks": {
            "train": train,
            "validation": validation,
            "sample_id_overlap": overlap[:20],
            "sample_id_overlap_count": len(overlap),
            "shared_text_across_splits": len(shared_text),
            "duplicate_keys": len(duplicates),
            "benchmark_expected_matches": len(benchmark_overlap),
            "benchmark_overlap_examples": benchmark_overlap[:5],
        },
        "passed": train["passed"]
        and validation["passed"]
        and not overlap
        and not shared_text
        and not duplicates
        and not benchmark_overlap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "python_corpus_v4_diagnostic",
                "train_records": train["records_checked"],
                "validation_records": validation["records_checked"],
                "train_failures": train["failure_count"],
                "validation_failures": validation["failure_count"],
                "sample_overlap": len(overlap),
                "shared_text": len(shared_text),
                "duplicate_keys": len(duplicates),
                "benchmark_overlap": len(benchmark_overlap),
                "passed": summary["passed"],
            }
        ),
        flush=True,
    )
    if not summary["passed"]:
        print(
            json.dumps(
                {
                    "train_failures": train["failures"][:10],
                    "validation_failures": validation["failures"][:10],
                    "duplicate_examples": duplicates[:5],
                }
            ),
            flush=True,
        )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
