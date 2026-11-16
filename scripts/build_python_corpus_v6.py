"""Build Python corpus v6: corpus v5 plus raw-prefix code-continuation pairs.

The v5 train/validation/dev files are carried forward byte-for-byte. New
records go to a dedicated ``continuation`` pool so the model learns to continue
a code prefix that is *not* wrapped in the instruction template; the v5
corpus had no continuation records and the model emitted EOS immediately on
raw-code prompts (161/164 HumanEval dev prompts produced zero tokens).

Continuations are derived only from already-licensed sources:

* verified MBPP train solutions (ids 11-510 and 601-974; CC-BY-4.0), and
* function/class units already present in the v5 code pool, whose repository,
  commit and SPDX license are carried in each parent record.

The prefix is complete source up to the first body statement (or up to the
first method for a class) and the response is the remainder, so indentation is
preserved exactly. MBPP dev ids 511-600 and every HumanEval record are never
included.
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
V5 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v5"
EXTERNAL = ROOT / "studio/workspace/external"
VERIFICATION = EXTERNAL / "verified_tasks_results.json"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v6"
CODE_CONTINUATIONS = 7200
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


def split_unit(code: str, unit_kind: str, unit_name: str) -> tuple[str, str] | None:
    """Split a complete unit into (prefix, continuation) at a statement boundary.

    The split never cuts a line, so indentation and whitespace survive verbatim.
    """
    tree = parse_ast(code)
    if tree is None:
        return None
    node = None
    for candidate in tree.body:
        if isinstance(candidate, (FUNCTION_NODES + (ast.ClassDef,))) and getattr(candidate, "name", None) == unit_name:
            node = candidate
            break
    if node is None:
        return None
    lines = code.splitlines()
    if unit_kind == "function" and isinstance(node, FUNCTION_NODES):
        if not node.body:
            return None
        split = node.body[0].end_lineno
    elif unit_kind == "class" and isinstance(node, ast.ClassDef):
        methods = [
            child
            for child in node.body
            if isinstance(child, (FUNCTION_NODES + (ast.ClassDef,)))
        ]
        if not methods:
            return None
        split = methods[0].lineno - 1
    else:
        return None
    if split is None or split <= 0 or split >= len(lines) - 1:
        return None
    prefix = "\n".join(lines[:split]).rstrip()
    response = "\n".join(lines[split:]).rstrip()
    if not prefix.strip() or not response.strip():
        return None
    return prefix, response


def benchmark_texts() -> list[tuple[int, str]]:
    doc = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    return [(task["task_id"], task["prompt"] + "\n" + task.get("expected", "")) for task in doc["tasks"]]


def contaminated(text: str, bench: list[tuple[int, str]]) -> tuple[int, float] | None:
    normalized = normalize(text)
    best = (None, 0.0)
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


def select_code_units(limit: int) -> list[str]:
    """Deterministically choose function/class units from the v5 code pool."""
    priorities: list[tuple[int, str]] = []
    with (V5 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"pool": "code"' not in line:
                continue
            record = json.loads(line)
            if record.get("pool") != "code" or record.get("origin") != "sourced":
                continue
            provenance = record.get("provenance") or {}
            if provenance.get("unit_kind") not in {"function", "class"}:
                continue
            if not provenance.get("unit_name"):
                continue
            priority = int(sha256_text(record["sample_id"])[:12], 16)
            priorities.append((priority, record["sample_id"]))
    priorities.sort()
    return [sample_id for _, sample_id in priorities[:limit]]


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    v5_manifest = json.loads((V5 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_texts()

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    continuation_meta: Counter = Counter()

    # 1. Verified MBPP train solutions: prefix = signature/docstring, response = body.
    verified = load_verified_mbpp_train()
    mbpp_added = 0
    for line in MBPP.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = int(row["task_id"])
        if task_id not in verified:
            builder.skipped["continuation_mbpp:not_verified"] += 1
            continue
        code = tidy(row["code"])
        if suspicious(code):
            builder.skipped["continuation_mbpp:suspicious"] += 1
            continue
        tree = parse_ast(code)
        if tree is None:
            builder.skipped["continuation_mbpp:invalid_ast"] += 1
            continue
        functions = [node for node in tree.body if isinstance(node, FUNCTION_NODES)]
        if len(functions) != 1:
            builder.skipped["continuation_mbpp:not_single_function"] += 1
            continue
        split = split_unit(code, "function", functions[0].name)
        if split is None:
            builder.skipped["continuation_mbpp:no_split"] += 1
            continue
        prefix, response = split
        hit = contaminated(prefix + "\n" + response, bench)
        if hit:
            contamination.append({"sample_id": f"pyv6-cont-mbpp:{task_id}", "benchmark_index": hit[0], "jaccard": hit[1]})
            builder.skipped["continuation_mbpp:benchmark_contamination"] += 1
            continue
        ok = builder.add(
            sample_id=f"pyv6-cont-mbpp:{task_id}",
            task_type="continuation",
            pool="continuation",
            category="code_continuation",
            level=3,
            prompt=prefix,
            response=response,
            provenance={
                "source": "google-research/google-research/mbpp",
                "dataset_commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "row": task_id,
                "verification": "canonical solution passed its own tests in the WSL2 sandbox",
                "derivation": "prefix = function header and docstring; response = remaining body",
            },
            split="train",
            origin="sourced_verified_external",
        )
        if ok:
            mbpp_added += 1
            continuation_meta["mbpp"] += 1

    # 2. Function/class units from the already-licensed v5 code pool.
    selected = select_code_units(CODE_CONTINUATIONS * 2)
    wanted = set(selected)
    code_added = 0
    license_counts: Counter = Counter()
    repo_counts: Counter = Counter()
    with (V5 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if '"pool": "code"' not in line:
                continue
            record = json.loads(line)
            if record.get("sample_id") not in wanted:
                continue
            wanted.discard(record["sample_id"])
            provenance = record.get("provenance") or {}
            code = tidy(record.get("response") or record.get("text") or "")
            if not code or suspicious(code):
                builder.skipped["continuation_code:quality"] += 1
                continue
            split = split_unit(code, provenance.get("unit_kind"), provenance.get("unit_name"))
            if split is None:
                builder.skipped["continuation_code:no_split"] += 1
                continue
            prefix, response = split
            hit = contaminated(prefix + "\n" + response, bench)
            if hit:
                contamination.append({"sample_id": record["sample_id"], "benchmark_index": hit[0], "jaccard": hit[1]})
                builder.skipped["continuation_code:benchmark_contamination"] += 1
                continue
            ok = builder.add(
                sample_id=f"pyv6-cont:{record['sample_id']}",
                task_type="continuation",
                pool="continuation",
                category="code_continuation",
                level=5,
                prompt=prefix,
                response=response,
                provenance={
                    "source": "nyxo-code-python-corpus-v5/code",
                    "parent_sample_id": record["sample_id"],
                    "repository_url": provenance.get("repository_url"),
                    "license_spdx": provenance.get("license_spdx"),
                    "commit": provenance.get("commit"),
                    "path": provenance.get("path"),
                    "unit_kind": provenance.get("unit_kind"),
                    "unit_name": provenance.get("unit_name"),
                    "derivation": "prefix = unit header and first body statement (or first method); response = remainder",
                },
                split="train",
                origin="sourced",
            )
            if ok:
                code_added += 1
                continuation_meta[provenance.get("unit_kind", "unit")] += 1
                license_counts[provenance.get("license_spdx") or "unknown"] += 1
                repo_counts[provenance.get("repository_url") or "unknown"] += 1
                if code_added >= CODE_CONTINUATIONS:
                    break

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V5 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V5 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V5 / "dev.jsonl").read_bytes())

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
        "dataset_version": "nyxo-code-python-corpus-v6",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": v5_manifest["dataset_version"],
            "dataset_id": v5_manifest["dataset_id"],
            "train_sha256": v5_manifest["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": v5_manifest["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Python-only corpus adding prompt-masked raw-code continuation pairs for EOS discipline on completion prompts",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "continuation": len(builder.records),
            "inherited_v5": v5_manifest["artifacts"]["train.jsonl"]["records"],
        },
        "continuation": {
            "mbpp_train": mbpp_added,
            "code_units": code_added,
            "by_source": dict(sorted(continuation_meta.items())),
            "licenses": dict(sorted(license_counts.items())),
            "repositories": len(repo_counts),
            "top_repositories": repo_counts.most_common(10),
            "method": "split complete function/class units at a statement boundary; prefix is the masked prompt, response is the continuation",
            "matched_inference_mode": "raw code prefix without the instruction template",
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
            "v5_parent": {
                "dataset_version": v5_manifest["dataset_version"],
                "dataset_id": v5_manifest["dataset_id"],
            },
            "mbpp": {
                "commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "license_evidence": "https://huggingface.co/api/datasets/google-research-datasets/mbpp",
                "train_problems": mbpp_added,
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
                "event": "corpus_v6",
                "output": str(output_dir),
                "continuations": len(builder.records),
                "mbpp": mbpp_added,
                "code_units": code_added,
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
