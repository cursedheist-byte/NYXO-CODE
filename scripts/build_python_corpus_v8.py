"""Build Python corpus v8: corpus v7 plus docstring-boundary continuation pairs.

Cycle 7 trained with a 20% continuation share and still emitted EOS on
158/164 HumanEval prompts. A direct probe showed why: after
``def f(...):\n    \"\"\"doc\"\"\"\n`` the checkpoint assigned P(EOS) = 0.97, because
almost every complete unit in the corpus ends after a newline and the docstring
boundary was under-represented among continuations (1,748 of 7,625 prefixes).

This corpus keeps the v7 train/validation/dev files byte-for-byte and adds one
continuation for every sourced function unit in the v5 code pool whose first
body statement is a docstring and which has more body after it. The prefix ends
with the docstring line plus its newline, matching the shape of a HumanEval
prompt; the response is the remaining indented body. Records already present in
v7 continuations (same prompt+response) are dropped.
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
)

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V5 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v5"
V7 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v7"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v8"
NEAR_DUPLICATE_THRESHOLD = 0.6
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


def benchmark_texts() -> list[tuple[str, str]]:
    doc = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    return [(task["task_id"], task["prompt"] + "\n" + task.get("expected", "")) for task in doc["tasks"]]


def contaminated(text: str, bench: list[tuple[str, str]]) -> tuple[str, float] | None:
    normalized = normalize(text)
    best = (None, 0.0)
    for task_id, reference in bench:
        if normalized == normalize(reference):
            return task_id, 1.0
        score = jaccard(text, reference)
        if score > best[1]:
            best = (task_id, score)
    if best[1] >= NEAR_DUPLICATE_THRESHOLD:
        return best
    return None


def docstring_split(code: str, unit_name: str) -> tuple[str, str] | None:
    """Split at the end of the first docstring statement; keep the newline."""
    tree = parse_ast(code)
    if tree is None:
        return None
    node = next(
        (c for c in tree.body if isinstance(c, FUNCTION_NODES) and c.name == unit_name),
        None,
    )
    if node is None or len(node.body) < 2:
        return None
    first = node.body[0]
    if not (
        isinstance(first, ast.Expr)
        and isinstance(first.value, ast.Constant)
        and isinstance(first.value.value, str)
    ):
        return None
    lines = code.splitlines()
    end = first.end_lineno
    if end is None or end <= 0 or end >= len(lines):
        return None
    prefix = "\n".join(lines[:end]) + "\n"
    response = "\n".join(lines[end:]).rstrip("\n")
    if not prefix.strip() or not response.strip():
        return None
    return prefix, response


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    v7_manifest = json.loads((V7 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_texts()

    existing: set[str] = set()
    existing_continuations = 0
    with (V7 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"pool": "continuation"' not in line:
                continue
            record = json.loads(line)
            if record.get("pool") != "continuation":
                continue
            existing_continuations += 1
            existing.add(sha256_text(record["prompt"] + record["response"]))

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    added = 0
    repos: Counter = Counter()
    licenses: Counter = Counter()
    seen_parents: set[str] = set()
    with (V5 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"pool": "code"' not in line:
                continue
            record = json.loads(line)
            if record.get("pool") != "code" or record.get("origin") != "sourced":
                continue
            provenance = record.get("provenance") or {}
            if provenance.get("unit_kind") != "function" or not provenance.get("unit_name"):
                continue
            parent = record["sample_id"]
            if parent in seen_parents:
                continue
            code = tidy(record.get("response") or record.get("text") or "")
            if not code or suspicious(code):
                builder.skipped["docstring_continuation:quality"] += 1
                continue
            split = docstring_split(code, provenance["unit_name"])
            if split is None:
                builder.skipped["docstring_continuation:no_docstring_split"] += 1
                continue
            prefix, response = split
            if sha256_text(prefix + response) in existing:
                builder.skipped["docstring_continuation:duplicate"] += 1
                continue
            hit = contaminated(prefix + "\n" + response, bench)
            if hit:
                contamination.append({"sample_id": parent, "benchmark_index": hit[0], "jaccard": round(hit[1], 4)})
                builder.skipped["docstring_continuation:benchmark_contamination"] += 1
                continue
            ok = builder.add(
                sample_id=f"pyv8-cont:{parent}",
                task_type="continuation",
                pool="continuation",
                category="code_continuation",
                level=5,
                prompt=prefix,
                response=response,
                provenance={
                    "source": "nyxo-code-python-corpus-v5/code",
                    "parent_sample_id": parent,
                    "repository_url": provenance.get("repository_url"),
                    "license_spdx": provenance.get("license_spdx"),
                    "commit": provenance.get("commit"),
                    "path": provenance.get("path"),
                    "unit_kind": "function",
                    "unit_name": provenance["unit_name"],
                    "derivation": "prefix = signature and first docstring statement plus newline; response = remaining body",
                },
                split="train",
                origin="sourced",
            )
            if ok:
                seen_parents.add(parent)
                added += 1
                repos[provenance.get("repository_url") or "unknown"] += 1
                licenses[provenance.get("license_spdx") or "unknown"] += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V7 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V7 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V7 / "dev.jsonl").read_bytes())

    def stats(path: Path) -> dict:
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

    train_stats = stats(train_path)
    validation_stats = stats(validation_path)
    manifest = {
        "approved_for_training": True,
        "schema_version": 1,
        "dataset_version": "nyxo-code-python-corpus-v8",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": v7_manifest["dataset_version"],
            "dataset_id": v7_manifest["dataset_id"],
            "train_sha256": v7_manifest["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": v7_manifest["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Continuation-heavy Python corpus matched to raw docstring prompt prefixes for completion-mode EOS discipline",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "docstring_continuations": added,
            "inherited_continuations": existing_continuations,
            "inherited_v7": v7_manifest["artifacts"]["train.jsonl"]["records"],
        },
        "continuation": {
            "method": "for each sourced function with a docstring first statement, prefix = signature + docstring + newline, response = remaining body",
            "matched_inference_mode": "raw code prefix ending at a docstring, as in HumanEval prompts",
            "kept_parents": added,
            "licenses": dict(sorted(licenses.items())),
            "repositories": len(repos),
            "top_repositories": repos.most_common(10),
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
        "external_sources": v7_manifest.get("external_sources"),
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
                "event": "corpus_v8",
                "output": str(output_dir),
                "docstring_continuations": added,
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
