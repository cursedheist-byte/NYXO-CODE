"""Build Python corpus v9: corpus v8 plus behaviour-stating verified task pairs.

Cycle 7 showed that adding the exact function name and signature to instructions
did not reduce NameError failures. The remaining short-task failures are
argument-binding and behavioural (33/70 name-agnostic MBPP dev tasks fail with
wrong arity or type), so v9 states the signature *and* the input/output
behaviour using the public MBPP example assertions, which are part of the
task specification and not derived from any test set.

Only verified MBPP train solutions (ids 11-510 and 601-974, CC-BY-4.0) are
used, exactly as in corpus v5. MBPP dev ids 511-600, HumanEval, and the frozen
benchmark are never included. The response code is unchanged and remains
sourced; the instruction text is marked ``origin=generated_from_sourced``.
The v8 train/validation/dev files are carried forward byte-for-byte.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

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
)

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V8 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v8"
EXTERNAL = ROOT / "studio/workspace/external"
VERIFICATION = EXTERNAL / "verified_tasks_results.json"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v9"
NEAR_DUPLICATE_THRESHOLD = 0.6
MAX_EXAMPLES = 3
MAX_EXAMPLE_CHARS = 160
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
PREFIX_RE = re.compile(
    r"^(?:write|create|implement)\s+(?:a\s+)?(?:python\s+)?(?:function|program|method)\s+(?:to|that|which)\s+",
    re.IGNORECASE,
)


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


def benchmark_texts() -> list[tuple[int, str]]:
    doc = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    return [(task["task_id"], task["prompt"] + "\n" + task.get("expected", "")) for task in doc["tasks"]]


def contaminated(text: str, bench: list[tuple[int, str]]) -> tuple[int, float] | None:
    normalized = normalize(text)
    best: tuple[int | None, float] = (None, 0.0)
    for task_id, reference in bench:
        score = jaccard(text, reference)
        if score > best[1]:
            best = (task_id, score)
    if best[1] >= NEAR_DUPLICATE_THRESHOLD or any(normalized == normalize(reference) for _, reference in bench):
        return best[0], round(best[1], 4)
    return None


def load_verified_mbpp_train() -> set[int]:
    verification = json.loads(VERIFICATION.read_text(encoding="utf-8"))
    return {
        int(record["source_id"])
        for record in verification["records"]
        if record["passed"] and record["dataset"] == "mbpp" and record["split"] == "train"
    }


def single_function(code: str) -> tuple[str, str] | None:
    tree = parse_ast(code)
    if tree is None:
        return None
    functions = [node for node in tree.body if isinstance(node, FUNCTION_NODES)]
    if len(functions) != 1:
        return None
    node = functions[0]
    for statement in tree.body:
        if statement is node:
            continue
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            continue
        return None
    return node.name, ast.unparse(node.args)


def describe(text: str) -> str:
    description = " ".join(text.split())
    stripped = PREFIX_RE.sub("", description).strip()
    removed = stripped != description
    description = stripped or description
    if not description:
        return ""
    if removed:
        description = description[0].upper() + description[1:]
    if not description.endswith("."):
        description += "."
    return description


def example_lines(test_list: list[str], name: str) -> list[str]:
    lines: list[str] = []
    for raw in test_list:
        candidate = raw.strip()
        if not candidate.startswith("assert "):
            continue
        candidate = candidate[len("assert ") :].strip()
        if "\n" in candidate or len(candidate) > MAX_EXAMPLE_CHARS:
            continue
        if name not in candidate:
            continue
        lines.append(candidate)
        if len(lines) >= MAX_EXAMPLES:
            break
    return lines


def build_instruction(text: str, name: str, args: str, examples: list[str]) -> str:
    parts = [f"Write a Python function `{name}` with the signature `def {name}({args}):`."]
    description = describe(text)
    if description:
        parts.append(description)
    if examples:
        parts.append("Examples:")
        parts.extend(examples)
    return "\n".join(parts)


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    v8_manifest = json.loads((V8 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_texts()
    verified = load_verified_mbpp_train()

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    stats: Counter = Counter()
    added = 0

    for line in MBPP.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = int(row["task_id"])
        if task_id not in verified:
            builder.skipped["behaviour_mbpp:not_verified"] += 1
            continue
        code = tidy(row["code"])
        if suspicious(code):
            builder.skipped["behaviour_mbpp:suspicious"] += 1
            continue
        function = single_function(code)
        if function is None:
            builder.skipped["behaviour_mbpp:not_single_function"] += 1
            continue
        name, args = function
        examples = example_lines(row.get("test_list") or [], name)
        if not examples:
            builder.skipped["behaviour_mbpp:no_examples"] += 1
            continue
        instruction = build_instruction(row.get("text") or "", name, args, examples)
        prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
        hit = contaminated(instruction + "\n" + code, bench)
        if hit:
            contamination.append({"sample_id": f"pyv9-mbpp:{task_id}", "benchmark_index": hit[0], "jaccard": hit[1]})
            builder.skipped["behaviour_mbpp:benchmark_contamination"] += 1
            continue
        ok = builder.add(
            sample_id=f"pyv9-mbpp:{task_id}",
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
                "row": task_id,
                "verification": "canonical solution passed its own tests in the WSL2 sandbox",
                "derivation": "instruction states the function name, signature and up to three public MBPP example assertions; response code unchanged",
                "parent_sample_id": f"pyv5-mbpp:{task_id}",
            },
            split="train",
            origin="generated_from_sourced",
        )
        if ok:
            added += 1
            stats["with_examples" if examples else "without_examples"] += 1
            stats[f"examples_{len(examples)}"] += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V8 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V8 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V8 / "dev.jsonl").read_bytes())

    def file_stats(path: Path) -> dict:
        size = path.stat().st_size
        records = tokens = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    records += 1
                    tokens += int(row.get("token_count") or 0)
        return {
            "bytes": size,
            "records": records,
            "tokens": tokens,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    train_stats = file_stats(train_path)
    validation_stats = file_stats(validation_path)
    manifest = {
        "approved_for_training": True,
        "schema_version": 1,
        "dataset_version": "nyxo-code-python-corpus-v9",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": v8_manifest["dataset_version"],
            "dataset_id": v8_manifest["dataset_id"],
            "train_sha256": v8_manifest["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": v8_manifest["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Python corpus adding behaviour-stating verified short-task pairs (name, signature, public example assertions)",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "behaviour_task_pairs": len(builder.records),
            "inherited_v8": v8_manifest["artifacts"]["train.jsonl"]["records"],
        },
        "behaviour_pairs": {
            "records": added,
            "by_example_count": dict(sorted(stats.items())),
            "method": "instruction = exact name + signature + up to three MBPP test_list assertions; response = verified solution",
            "generated_text": "instruction only; response code is unchanged and remains sourced",
            "origin": "generated_from_sourced",
            "max_examples": MAX_EXAMPLES,
        },
        "artifacts": {
            "train.jsonl": train_stats,
            "validation.jsonl": validation_stats,
            "dev.jsonl": {
                "bytes": dev_path.stat().st_size,
                "records": sum(1 for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()),
                "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            },
        },
        "external_sources": {
            "v8_parent": {
                "dataset_version": v8_manifest["dataset_version"],
                "dataset_id": v8_manifest["dataset_id"],
            },
            "mbpp": {
                "commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "train_problems_verified": len(verified),
                "dev_problems_excluded": 90,
            },
            "human-eval": {
                "license_spdx": "MIT",
                "usage": "development split only; never trained",
            },
        },
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "method": "normalized 4-word-shingle Jaccard >= 0.6 or exact normalized match against benchmark prompt + expected",
            "dropped": len(contamination),
            "examples": contamination[:10],
        },
        "skipped": dict(sorted(builder.skipped.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v9",
                "output": str(output_dir),
                "behaviour_records": len(builder.records),
                "by_examples": dict(sorted(stats.items())),
                "contamination_dropped": len(contamination),
                "train": train_stats,
                "validation": validation_stats,
                "skipped": dict(sorted(builder.skipped.items())),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
