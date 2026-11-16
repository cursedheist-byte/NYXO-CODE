"""Build Python corpus v7: corpus v6 plus name-adherence instruction variants.

The benchmark and dev failures show the model often ignores a function name
that is stated in the instruction (``subtract``, ``power``, ``read_lines``)
and invents a different name, which makes otherwise-testable code fail with
NameError. This builder derives name-aware instruction records from two
already-licensed sources:

* single-function units in the v6 instruction pool (repository provenance is
  inherited from the parent record), and
* verified MBPP train task pairs.

The code response is unchanged; only the instruction text is augmented with
the function name and signature. Records are marked
``origin=generated_from_sourced`` so sourced code and generated instruction
text stay separately identifiable. The v6 train/validation/dev files are
carried forward byte-for-byte.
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
from build_python_corpus_v4 import Builder, parse_ast, sha256_text, suspicious, tidy  # noqa: E402

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V6 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v6"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v7"
CODE_NAMED = 6000
NEAR_DUPLICATE_THRESHOLD = 0.6
PROMPT_RE = re.compile(r"### Instruction:\n(.*?)\n### Input:\n(.*?)### Response:\n", re.DOTALL)
FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)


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


def benchmark_instructions() -> list[str]:
    doc = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    instructions = []
    for task in doc["tasks"]:
        match = PROMPT_RE.match(task["prompt"])
        instructions.append(match.group(1) if match else task["prompt"])
    return instructions


def single_function(code: str) -> tuple[str, str] | None:
    tree = parse_ast(code)
    if tree is None:
        return None
    functions = [node for node in tree.body if isinstance(node, FUNCTION_NODES)]
    if len(functions) != 1:
        return None
    node = functions[0]
    if node.name.startswith("_") or node.name in {"main"}:
        return None
    # Only units that are essentially the function itself: imports and a module
    # docstring may precede it, but not script-style top-level statements.
    for statement in tree.body:
        if statement is node:
            continue
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str):
            continue
        return None
    return node.name, ast.unparse(node.args)


def rewrite_prompt(prompt: str, instruction: str, input_block: str) -> str:
    return f"### Instruction:\n{instruction}\n### Input:\n{input_block}### Response:\n"


def name_instruction(instruction: str, name: str, args: str, variant: int) -> str:
    if variant % 2 == 0:
        return f"Write a Python function {name}({args}). {instruction}"
    return f"{instruction} The required function name is `{name}`."


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    v6_manifest = json.loads((V6 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_instructions()

    # Deterministic selection of single-function instruction records.
    priorities: list[tuple[int, str]] = []
    with (V6 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"pool": "instruction"' not in line:
                continue
            record = json.loads(line)
            if record.get("pool") != "instruction":
                continue
            match = PROMPT_RE.match(record.get("prompt") or "")
            if not match or len(match.group(1).split()) < 4:
                continue
            priorities.append((int(sha256_text(record["sample_id"])[:12], 16), record["sample_id"]))
    priorities.sort()
    wanted = {sample_id for _, sample_id in priorities[: CODE_NAMED * 3]}

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    by_variant: Counter = Counter()
    code_added = mbpp_added = 0

    with (V6 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not wanted:
                break
            if '"pool": "instruction"' not in line:
                continue
            record = json.loads(line)
            if record.get("sample_id") not in wanted:
                continue
            wanted.discard(record["sample_id"])
            match = PROMPT_RE.match(record["prompt"])
            if not match:
                builder.skipped["named_instruction:prompt_format"] += 1
                continue
            instruction, input_block = match.group(1), match.group(2)
            code = tidy(record["response"])
            if suspicious(code):
                builder.skipped["named_instruction:suspicious"] += 1
                continue
            function = single_function(code)
            if function is None:
                builder.skipped["named_instruction:not_single_function"] += 1
                continue
            name, args = function
            if name in instruction:
                builder.skipped["named_instruction:name_already_present"] += 1
                continue
            variant = int(sha256_text(record["sample_id"])[:8], 16)
            new_instruction = name_instruction(instruction, name, args, variant)
            normalized = normalize(new_instruction)
            worst = max((jaccard(new_instruction, reference), index) for index, reference in enumerate(bench))
            exact = any(normalized == normalize(reference) for reference in bench)
            if worst[0] >= NEAR_DUPLICATE_THRESHOLD or exact:
                contamination.append({"sample_id": record["sample_id"], "benchmark_index": worst[1], "jaccard": round(worst[0], 4)})
                builder.skipped["named_instruction:benchmark_contamination"] += 1
                continue
            provenance = dict(record.get("provenance") or {})
            provenance.update(
                {
                    "source": "nyxo-code-python-corpus-v6/instruction",
                    "parent_sample_id": record["sample_id"],
                    "generated_by": "name_adherence_augmentation",
                    "derivation": "instruction text augmented with the exact function name and signature",
                }
            )
            ok = builder.add(
                sample_id=f"pyv7-name:{record['sample_id']}",
                task_type="named_instruction",
                pool="instruction",
                category="named_instruction",
                level=record.get("level"),
                prompt=rewrite_prompt(record["prompt"], new_instruction, input_block),
                response=code,
                provenance=provenance,
                split="train",
                origin="generated_from_sourced",
            )
            if ok:
                code_added += 1
                by_variant["instruction_prefix" if variant % 2 == 0 else "instruction_suffix"] += 1
                if code_added >= CODE_NAMED:
                    break

    # MBPP verified task pairs get the same treatment (871 parents in v6).
    with (V6 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"task_type": "verified_short_task"' not in line:
                continue
            record = json.loads(line)
            if record.get("task_type") != "verified_short_task":
                continue
            match = PROMPT_RE.match(record["prompt"])
            if not match:
                builder.skipped["named_mbpp:prompt_format"] += 1
                continue
            instruction, input_block = match.group(1), match.group(2)
            code = tidy(record["response"])
            function = single_function(code)
            if function is None:
                builder.skipped["named_mbpp:not_single_function"] += 1
                continue
            name, args = function
            if name in instruction:
                builder.skipped["named_mbpp:name_already_present"] += 1
                continue
            new_instruction = name_instruction(instruction, name, args, int(sha256_text(record["sample_id"])[:8], 16))
            normalized = normalize(new_instruction)
            worst = max((jaccard(new_instruction, reference), index) for index, reference in enumerate(bench))
            exact = any(normalized == normalize(reference) for reference in bench)
            if worst[0] >= NEAR_DUPLICATE_THRESHOLD or exact:
                contamination.append({"sample_id": record["sample_id"], "benchmark_index": worst[1], "jaccard": round(worst[0], 4)})
                builder.skipped["named_mbpp:benchmark_contamination"] += 1
                continue
            provenance = dict(record.get("provenance") or {})
            provenance.update(
                {
                    "source": "nyxo-code-python-corpus-v6/task_pairs",
                    "parent_sample_id": record["sample_id"],
                    "generated_by": "name_adherence_augmentation",
                    "derivation": "instruction text augmented with the exact MBPP solution function name",
                }
            )
            ok = builder.add(
                sample_id=f"pyv7-named-mbpp:{record['sample_id']}",
                task_type="verified_short_task",
                pool="task_pairs",
                category="verified_short_task",
                level=3,
                prompt=rewrite_prompt(record["prompt"], new_instruction, input_block),
                response=code,
                provenance=provenance,
                split="train",
                origin="generated_from_sourced",
            )
            if ok:
                mbpp_added += 1
                by_variant["mbpp"] += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V6 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V6 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V6 / "dev.jsonl").read_bytes())

    def stats(path: Path) -> dict:
        records = tokens = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    records += 1
                    tokens += int(row.get("token_count") or 0)
        return {
            "bytes": path.stat().st_size,
            "records": records,
            "tokens": tokens,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    train_stats = stats(train_path)
    validation_stats = stats(validation_path)
    manifest = {
        "approved_for_training": True,
        "schema_version": 1,
        "dataset_version": "nyxo-code-python-corpus-v7",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": v6_manifest["dataset_version"],
            "dataset_id": v6_manifest["dataset_id"],
            "train_sha256": v6_manifest["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": v6_manifest["artifacts"]["validation.jsonl"]["sha256"],
            "continuation_records": v6_manifest["pools"]["continuation"],
        },
        "purpose": "Python corpus with prompt-masked continuations and name-adherence instruction variants",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "named_instruction": code_added,
            "named_mbpp_to_task_pairs": mbpp_added,
            "continuation_inherited": v6_manifest["pools"]["continuation"],
            "inherited_v6": v6_manifest["artifacts"]["train.jsonl"]["records"],
        },
        "name_augmentation": {
            "records": len(builder.records),
            "by_group": dict(sorted(by_variant.items())),
            "method": "instruction text prepended with 'Write a Python function name(args).' or appended with the required function name",
            "generated_text": "instruction only; response code is unchanged and remains sourced",
            "origin": "generated_from_sourced",
            "code_units_available": len(priorities),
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
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "method": "normalized 4-word-shingle Jaccard >= 0.6 or exact normalized match against benchmark instructions",
            "dropped": len(contamination),
            "examples": contamination[:10],
        },
        "skipped": dict(sorted(builder.skipped.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v7",
                "output": str(output_dir),
                "named_records": len(builder.records),
                "named_instruction": code_added,
                "named_mbpp": mbpp_added,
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
