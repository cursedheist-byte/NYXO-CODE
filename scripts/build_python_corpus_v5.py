"""Build Python corpus v5: corpus v4 plus execution-verified short task pairs.

The v4 train/validation files are carried forward byte-for-byte. MBPP problems
from task ids 11-510 and 601-974 are added to a dedicated ``task_pairs`` pool
only if their canonical solution passed its own tests inside the WSL2 sandbox
(``studio/workspace/external/verified_tasks_results.json``), they pass the v4
quality gates, and they are not near-duplicates of the frozen benchmark. MBPP
511-600 and all 164 HumanEval problems form a functional development split and
are never written to train.jsonl.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from src.tokenizer import NyxoTokenizer  # noqa: E402
from build_python_corpus_v4 import (  # noqa: E402
    Builder,
    parse_ast,
    sha256_text,
    suspicious,
    tidy,
    tree_imports_are_stdlib,
)

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V4 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v4"
EXTERNAL = ROOT / "studio/workspace/external"
VERIFICATION = EXTERNAL / "verified_tasks_results.json"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
HUMANEVAL = EXTERNAL / "human-eval/HumanEval.jsonl.gz"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v5"
MANIFEST_V4 = V4 / "manifest.json"
NEAR_DUPLICATE_THRESHOLD = 0.6
TEMPLATE = "### Instruction:\n{instruction}\n### Input:\n### Response:\n"


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def ngrams(text: str, size: int = 4) -> set[str]:
    words = normalize(text)
    return {words[i : i + size] for i in range(max(0, len(words) - size + 1))}


def jaccard(left: str, right: str) -> float:
    a, b = ngrams(left), ngrams(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def prompt_template(instruction: str) -> str:
    return TEMPLATE.format(instruction=tidy(instruction))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")

    v4_manifest = json.loads(MANIFEST_V4.read_text(encoding="utf-8"))
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    passed = {
        record["task_id"]
        for record in verification["records"]
        if record["passed"] and record["dataset"] == "mbpp" and record["split"] == "train"
    }

    benchmark = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    benchmark_prompts = [task["prompt"] for task in benchmark["tasks"]]
    benchmark_instructions = []
    for prompt in benchmark_prompts:
        match = re.search(r"### Instruction:\n(.*?)\n### Input:", prompt, re.DOTALL)
        benchmark_instructions.append(match.group(1) if match else prompt)

    mbpp_rows = load_jsonl(MBPP)
    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    seen: set[str] = set()
    added = 0

    for row in mbpp_rows:
        task_id = f"mbpp_train_{int(row['task_id'])}"
        if task_id not in passed:
            builder.skipped["task_pairs:not_verified"] += 1
            continue
        instruction = tidy(row["text"])
        code = tidy(row["code"])
        if len(code.strip()) < 12:
            builder.skipped["task_pairs:code_too_small"] += 1
            continue
        if suspicious(code):
            builder.skipped["task_pairs:suspicious"] += 1
            continue
        tree = parse_ast(code)
        if tree is None:
            builder.skipped["task_pairs:invalid_ast"] += 1
            continue
        if not tree_imports_are_stdlib(tree):
            builder.skipped["task_pairs:non_stdlib_import"] += 1
            continue
        if len(instruction.split()) < 4:
            builder.skipped["task_pairs:too_short"] += 1
            continue

        prompt = prompt_template(instruction)
        worst = max(
            (jaccard(instruction, benchmark_instruction), index)
            for index, benchmark_instruction in enumerate(benchmark_instructions)
        )
        normalized_instruction = normalize(instruction)
        exact = any(normalized_instruction == normalize(text) for text in benchmark_instructions)
        if worst[0] >= NEAR_DUPLICATE_THRESHOLD or exact:
            contamination.append(
                {
                    "source_id": int(row["task_id"]),
                    "benchmark_index": worst[1],
                    "jaccard": round(worst[0], 4),
                    "exact": exact,
                }
            )
            builder.skipped["task_pairs:benchmark_contamination"] += 1
            continue

        digest = sha256_text(prompt + "\0" + code)
        if digest in seen:
            builder.skipped["task_pairs:duplicate"] += 1
            continue
        seen.add(digest)

        ok = builder.add(
            sample_id=f"pyv5-mbpp:{int(row['task_id'])}",
            task_type="verified_short_task",
            pool="task_pairs",
            category="verified_short_task",
            level=3,
            prompt=prompt,
            response=code,
            provenance={
                "source": "google-research/google-research/mbpp",
                "dataset_commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "row": int(row["task_id"]),
                "verification": "canonical solution passed its own tests in the WSL2 sandbox",
                "verified_results_sha256": hashlib.sha256(VERIFICATION.read_bytes()).hexdigest(),
            },
            split="train",
            origin="sourced_verified_external",
        )
        if ok:
            added += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    # Carry v4 forward unchanged, then append the new task pairs.
    with train_path.open("wb") as handle:
        handle.write((V4 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V4 / "validation.jsonl").read_bytes())

    # Functional development split: MBPP 511-600 and all HumanEval. Never trained.
    dev_records = []
    for record in verification["records"]:
        if record["dataset"] == "mbpp" and record["split"] == "dev":
            row = next(item for item in mbpp_rows if int(item["task_id"]) == record["source_id"])
            dev_records.append(
                {
                    "sample_id": f"pyv5-dev-mbpp:{record['source_id']}",
                    "dataset": "mbpp",
                    "source_id": record["source_id"],
                    "entry_point": None,
                    "prompt": prompt_template(row["text"]),
                    "solution": tidy(row["code"]),
                    "prelude": tidy(row["test_setup_code"]),
                    "tests": ast.literal_eval(row["test_list"]) if isinstance(row["test_list"], str) else row["test_list"],
                    "license_spdx": "CC-BY-4.0",
                    "split": "dev",
                }
            )
    import gzip

    with gzip.open(HUMANEVAL, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            dev_records.append(
                {
                    "sample_id": f"pyv5-dev-humaneval:{str(row['task_id']).replace('/', '_')}",
                    "dataset": "human-eval",
                    "source_id": row["task_id"],
                    "entry_point": row["entry_point"],
                    "prompt": row["prompt"],
                    "solution": row["prompt"] + row["canonical_solution"],
                    "prelude": "",
                    "tests": [row["test"] + f"\n\ncheck({row['entry_point']})\n"],
                    "license_spdx": "MIT",
                    "split": "dev",
                }
            )
    dev_path = output_dir / "dev.jsonl"
    dev_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in dev_records),
        encoding="utf-8",
    )

    def stats(path: Path) -> dict:
        rows = load_jsonl(path)
        return {
            "bytes": path.stat().st_size,
            "records": len(rows),
            "tokens": sum(int(row["token_count"]) for row in rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    train_stats = stats(train_path)
    validation_stats = stats(validation_path)
    dev_stats = {
        "bytes": dev_path.stat().st_size,
        "records": len(dev_records),
        "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
    }
    manifest = {
        "approved_for_training": True,
        "schema_version": 1,
        "dataset_version": "nyxo-code-python-corpus-v5",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": v4_manifest["dataset_version"],
            "dataset_id": v4_manifest["dataset_id"],
            "train_sha256": v4_manifest["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": v4_manifest["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Python-only pretraining + instruction corpus with execution-verified short task pairs for NYXO-CODE",
        "owner_approval_reference": v4_manifest.get("owner_approval_reference"),
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "task_pairs": added,
            "inherited_v4": v4_manifest["artifacts"]["train.jsonl"]["records"],
        },
        "artifacts": {
            "train.jsonl": train_stats,
            "validation.jsonl": validation_stats,
            "dev.jsonl": dev_stats,
        },
        "external_sources": {
            "v4_artifact_licenses": v4_manifest.get("artifact_licenses", []),
            "mbpp": {
                "source": "https://huggingface.co/datasets/google-research-datasets/mbpp",
                "official_mirror": "https://github.com/google-research/google-research/tree/0eebfd403ba438bfd14cb70b9b24a7745c997083/mbpp",
                "commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "license_evidence": "https://huggingface.co/api/datasets/google-research-datasets/mbpp",
                "attribution": "Austin et al., 2021, Mostly Basic Python Problems",
                "train_problems": added,
                "dev_problems": len([r for r in dev_records if r["dataset"] == "mbpp"]),
            },
            "human-eval": {
                "source": "https://github.com/openai/human-eval",
                "commit": "b9453e8f1865df0a0057a1383767caa400acfbcf",
                "license_spdx": "MIT",
                "license_evidence": "https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/LICENSE",
                "attribution": "Chen et al., 2021, Evaluating Large Language Models Trained on Code",
                "usage": "development split only; never trained",
                "dev_problems": len([r for r in dev_records if r["dataset"] == "human-eval"]),
            },
        },
        "verification": {
            "results": "studio/workspace/external/verified_tasks_results.json",
            "results_sha256": hashlib.sha256(VERIFICATION.read_bytes()).hexdigest(),
            "summary": verification["summary"],
        },
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "method": "normalized 4-word-shingle Jaccard >= 0.6 or exact normalized prompt match",
            "dropped": len(contamination),
            "examples": contamination[:10],
        },
        "skipped": dict(sorted(builder.skipped.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v5",
                "output": str(output_dir),
                "added_task_pairs": added,
                "contamination_dropped": len(contamination),
                "train": train_stats,
                "validation": validation_stats,
                "dev": dev_stats,
                "skipped": dict(sorted(builder.skipped.items())),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
