"""Diagnose the Python curriculum dataset before trusting its training loss.

Checks are read-only. No generated code is executed.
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

DATASET_DIR = ROOT / "studio/workspace/datasets/nyxo-code-python-curriculum-v1"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
OUTPUT = ROOT / "docs/evaluation/phase7_python_curriculum_v1_diagnostic.json"
CONTEXT = 256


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
    index = min(len(ordered) - 1, int(len(ordered) * fraction))
    return ordered[index]


def check_split(
    path: Path,
    split_name: str,
    manifest: dict[str, Any],
    tokenizer: NyxoTokenizer,
    *,
    sample_limit: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    failures: list[str] = []
    counts: Counter = Counter()
    lengths: dict[str, list[int]] = {}
    template_prompts = 0
    masked_prompts = 0
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            records.append(record)
        if sample_limit is not None:
            records = records[:sample_limit]
    for record in records:
        counts[f"task:{record['task_type']}"] += 1
        counts[f"level:{record['level']}"] += 1
        counts[f"origin:{record['origin']}"] += 1
        text = record["text"]
        ids = tokenizer.encode(text, add_special_tokens=True)
        lengths.setdefault(record["task_type"], []).append(len(ids))
        if len(ids) < 4 or len(ids) > CONTEXT:
            failures.append(f"{record['sample_id']}:length:{len(ids)}")
        if ids[0] != bos or ids[-1] != eos:
            failures.append(f"{record['sample_id']}:boundary")
        if ids.count(bos) != 1 or ids.count(eos) != 1:
            failures.append(f"{record['sample_id']}:repeated_special")
        if not text.endswith("\n"):
            failures.append(f"{record['sample_id']}:final_newline")
        if tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) != text:
            failures.append(f"{record['sample_id']}:roundtrip")
        prompt = record["prompt"]
        if prompt:
            if not text.startswith(prompt):
                failures.append(f"{record['sample_id']}:prompt_prefix")
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
            split = 0
            limit = min(len(prompt_ids), len(ids))
            while split < limit and prompt_ids[split] == ids[split]:
                split += 1
            if split < 2 or split >= len(ids) - 1:
                failures.append(f"{record['sample_id']}:mask_range:{split}/{len(ids)}")
            masked_prompts += 1
        else:
            split = 1
        if record["task_type"] in {"pretrain_code"} and split != 1:
            failures.append(f"{record['sample_id']}:pretrain_masked")
        if record["task_type"] == "continuation":
            head = prompt.rstrip()
            if not head.endswith(":"):
                failures.append(f"{record['sample_id']}:continuation_boundary")
            if not record["response"].strip():
                failures.append(f"{record['sample_id']}:continuation_empty")
        if "### Instruction:" in text:
            template_prompts += 1
            if not prompt.startswith("### Instruction:") or not prompt.endswith("### Response:\n"):
                failures.append(f"{record['sample_id']}:template_shape")
        if record["origin"] == "generated":
            provenance = record.get("provenance") or {}
            if provenance.get("executed") is not False:
                failures.append(f"{record['sample_id']}:execution_flag")
            if record["task_type"] in {"exercise", "test", "debug", "project", "instruction"}:
                try:
                    ast.parse(record["response"])
                except SyntaxError:
                    failures.append(f"{record['sample_id']}:response_syntax")
            if record["task_type"] == "explanation" and not record["response"].strip():
                failures.append(f"{record['sample_id']}:empty_explanation")
        if record["task_type"] == "instruction":
            provenance = record.get("provenance") or {}
            if provenance.get("derivation") != "docstring":
                failures.append(f"{record['sample_id']}:instruction_provenance")
    artifact = manifest["artifacts"][f"{split_name}.jsonl"]
    actual = sha256_file(path)
    if actual != artifact["sha256"]:
        failures.append(f"artifact_hash:{actual}")
    return (
        {
            "split": split_name,
            "records": len(records),
            "records_in_manifest": artifact["records"],
            "sha256": actual,
            "sha256_matches_manifest": actual == artifact["sha256"],
            "masked_prompts": masked_prompts,
            "template_prompts": template_prompts,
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
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_PATH)
    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    train, train_records = check_split(args.dataset_dir / "train.jsonl", "train", manifest, tokenizer)
    validation, validation_records = check_split(
        args.dataset_dir / "validation.jsonl", "validation", manifest, tokenizer
    )

    train_ids = {record["sample_id"] for record in train_records}
    validation_ids = {record["sample_id"] for record in validation_records}
    overlap = sorted(train_ids & validation_ids)
    train_hashes = {(record["sha256"], record["task_type"]) for record in train_records}
    shared_text = [
        record["sample_id"]
        for record in validation_records
        if (record["sha256"], record["task_type"]) in train_hashes
    ]

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    benchmark_codes = {
        " ".join(task["expected"].split()) for task in benchmark["tasks"]
    }
    dataset_responses = {" ".join(record["response"].split()) for record in train_records}
    benchmark_overlap = sorted(benchmark_codes & dataset_responses)

    summary = {
        "dataset_version": manifest["dataset_version"],
        "dataset_id": manifest["dataset_id"],
        "checks": {
            "train": train,
            "validation": validation,
            "sample_id_overlap": overlap[:20],
            "sample_id_overlap_count": len(overlap),
            "shared_text_count": len(shared_text),
            "benchmark_expected_in_train": len(benchmark_overlap),
            "benchmark_overlap_examples": benchmark_overlap[:5],
        },
        "passed": train["passed"]
        and validation["passed"]
        and not overlap
        and not shared_text
        and not benchmark_overlap,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "python_curriculum_diagnostic",
                "train_records": train["records"],
                "validation_records": validation["records"],
                "train_failures": train["failure_count"],
                "validation_failures": validation["failure_count"],
                "sample_overlap": len(overlap),
                "shared_text": len(shared_text),
                "benchmark_overlap": len(benchmark_overlap),
                "passed": summary["passed"],
            }
        ),
        flush=True,
    )
    if not summary["passed"]:
        print(json.dumps({"train_failures": train["failures"][:10], "validation_failures": validation["failures"][:10]}), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
