"""Build Python corpus v10: corpus v9 plus name/import/compact adherence pairs.

Cycle 10 showed that more steps on corpus v9 do not move functional results.
The remaining measurable residues on 302 held-out tasks are undefined locals
(4 benchmark failures), missing imports (``re`` used without ``import re``),
truncated output (31/302 parse failures) and short implementations that do not
terminate. v10 keeps the v9 mixture and adds three targeted data types:

1. ``import_adherence``: verified MBPP train solutions that already import a
   module, re-rendered with an instruction that asks for the imports.
2. ``variable_adherence``: verified MBPP train solutions that assign a named
   local container, re-rendered with an instruction that states the name.
3. ``authored_compact``: 70 newly authored tasks (module-level variable names,
   import requirements, compact implementations) whose reference solutions are
   executed in the WSL2 sandbox before they enter the corpus.

Response code is never rewritten: MBPP responses are the original verified
solutions, authored responses are NYXO-authored and sandbox-verified. MBPP dev
ids 511-600, HumanEval, the frozen benchmark and the 322-task held-out suite are
never trained on. The v9 train/validation/dev files are carried forward
byte-for-byte.
"""

from __future__ import annotations

import ast
import builtins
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
from build_python_corpus_v4 import Builder, parse_ast, suspicious, tidy  # noqa: E402
from build_python_corpus_v9 import (  # noqa: E402
    benchmark_texts,
    contaminated,
    describe,
    example_lines,
    load_verified_mbpp_train,
    single_function,
)
from training_tasks_v10 import TASKS as AUTHORED  # noqa: E402
from verify_short_tasks import build_workspace, run_sandbox  # noqa: E402

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V9 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v9"
EXTERNAL = ROOT / "studio/workspace/external"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
HELDOUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v10"
WORKSPACE = ROOT / "studio/workspace/corpus_v10_sandbox"
NEAR_DUPLICATE_THRESHOLD = 0.6
MAX_IMPORT_VARIANTS = 400
MAX_VARIABLE_VARIANTS = 300
MAX_VARIABLE_NAMES = 2
IMPORT_MODULES = {"re", "math", "collections", "heapq", "statistics", "itertools", "functools", "string"}
BUILTINS = set(dir(builtins))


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


def heldout_texts() -> list[tuple[str, str]]:
    rows = [json.loads(line) for line in HELDOUT.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(row["sample_id"], row["prompt"] + "\n" + row["solution"]) for row in rows]


def collides(text: str, references: list[tuple[str, str]]) -> tuple[str, float] | None:
    normalized = normalize(text)
    best: tuple[str | None, float] = (None, 0.0)
    for identifier, reference in references:
        score = jaccard(text, reference)
        if score > best[1]:
            best = (identifier, score)
        if normalized == normalize(reference):
            return identifier, 1.0
    if best[1] >= NEAR_DUPLICATE_THRESHOLD:
        return best[0], round(best[1], 4)
    return None


def imported_modules(code: str) -> list[str]:
    tree = parse_ast(code)
    if tree is None:
        return []
    modules: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.extend(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module.split(".")[0])
    return sorted({module for module in modules if module in IMPORT_MODULES})


def container_names(code: str, function_args: set[str]) -> list[str]:
    tree = parse_ast(code)
    if tree is None:
        return []
    assigned: Counter = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned[target.id] += 1
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            assigned[node.target.id] += 1
    text = ast.unparse(tree)
    names = []
    for name in sorted(assigned):
        if len(name) < 4 or name in function_args or name in BUILTINS:
            continue
        if name.startswith("_"):
            continue
        if text.count(name) < 2:
            continue
        names.append(name)
    return names[:MAX_VARIABLE_NAMES]


def verified_authored() -> tuple[list[dict], list[dict]]:
    sandbox_tasks = [
        {
            "task_id": task["task_id"],
            "solution": task["solution"],
            "prelude": "",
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


def main() -> int:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    manifest_v9 = json.loads((V9 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_texts()
    heldout = heldout_texts()
    verified_ids = load_verified_mbpp_train()

    published_ids = {
        json.loads(line)["provenance"]["row"]
        for line in (V9 / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("sample_id", "").startswith("pyv9-mbpp:")
    }

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    contamination: list[dict] = []
    collision: list[dict] = []
    stats: Counter = Counter()
    import_added = variable_added = 0

    for line in MBPP.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task_id = int(row["task_id"])
        if task_id not in verified_ids or task_id not in published_ids:
            continue
        code = tidy(row["code"])
        if suspicious(code):
            continue
        function = single_function(code)
        if function is None:
            continue
        name, args = function
        examples = example_lines(row.get("test_list") or [], name)
        if not examples:
            continue
        description = describe(row.get("text") or "")
        example_block = "\n".join(["Examples:", *examples]) if examples else ""
        modules = imported_modules(code)
        if modules and import_added < MAX_IMPORT_VARIANTS:
            instruction = "\n".join(
                part
                for part in [
                    f"Write a Python function `{name}` with the signature `def {name}({args}):`.",
                    "Import the modules you need.",
                    description,
                    example_block,
                ]
                if part
            )
            prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
            hit = contaminated(instruction + "\n" + code, bench) or collides(prompt + code, heldout)
            if hit:
                collision.append({"sample_id": f"pyv10-imp:{task_id}", "match": hit})
            elif builder.add(
                sample_id=f"pyv10-imp:{task_id}",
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
                    "derivation": f"instruction adds an explicit import requirement for {', '.join(modules)}; response code unchanged",
                    "parent_sample_id": f"pyv9-mbpp:{task_id}",
                },
                split="train",
                origin="generated_from_sourced",
            ):
                import_added += 1
                stats["imports"] += 1
        function_node = [
            node for node in parse_ast(code).body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ][0]
        argument_names = {argument.arg for argument in function_node.args.args}
        argument_names |= {argument.arg for argument in function_node.args.kwonlyargs}
        names = container_names(code, argument_names) if variable_added < MAX_VARIABLE_VARIANTS else []
        if names:
            anchors = " ".join(f"Use a local variable named `{candidate}`." for candidate in names)
            instruction = "\n".join(
                part
                for part in [
                    f"Write a Python function `{name}` with the signature `def {name}({args}):`.",
                    anchors,
                    description,
                    example_block,
                ]
                if part
            )
            prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
            hit = contaminated(instruction + "\n" + code, bench) or collides(prompt + code, heldout)
            if hit:
                collision.append({"sample_id": f"pyv10-var:{task_id}", "match": hit})
            elif builder.add(
                sample_id=f"pyv10-var:{task_id}",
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
                    "derivation": "instruction states local variable names taken from the verified solution; response code unchanged",
                    "parent_sample_id": f"pyv9-mbpp:{task_id}",
                },
                split="train",
                origin="generated_from_sourced",
            ):
                variable_added += 1
                stats["variables"] += 1
                stats[f"variables_{len(names)}"] += 1

    authored_verified, authored_rejected = verified_authored()
    authored_added = 0
    for task in authored_verified:
        prompt = task["prompt"]
        text = prompt + task["solution"]
        hit = contaminated(text, bench) or collides(text, heldout)
        if hit:
            collision.append({"sample_id": task["task_id"], "match": hit})
            continue
        if builder.add(
            sample_id=task["task_id"],
            task_type="verified_short_task",
            pool="task_pairs",
            category="verified_short_task",
            level=2,
            prompt=prompt,
            response=task["solution"],
            provenance={
                "source": "authored_for_nyxo_code",
                "license_spdx": "LicenseRef-Authored-NYXO",
                "task_id": task["task_id"],
                "verification": "reference solution executed against its tests in the WSL2 sandbox",
                "derivation": f"authored for training; kind={task['kind']}",
            },
            split="train",
            origin="generated_for_nyxo_code",
        ):
            authored_added += 1
            stats[f"authored_{task['kind']}"] += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V9 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V9 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V9 / "dev.jsonl").read_bytes())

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
        "dataset_version": "nyxo-code-python-corpus-v10",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": manifest_v9["dataset_version"],
            "dataset_id": manifest_v9["dataset_id"],
            "train_sha256": manifest_v9["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": manifest_v9["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Python corpus adding import-adherence, variable-name-adherence and compact authored pairs after cycle 10",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "new_task_pairs": len(builder.records),
            "inherited_v9": manifest_v9["artifacts"]["train.jsonl"]["records"],
        },
        "new_pairs": {
            "import_adherence": import_added,
            "variable_adherence": variable_added,
            "authored_verified": authored_added,
            "authored_rejected": authored_rejected,
            "by_kind": dict(sorted(stats.items())),
            "method": "MBPP pairs reuse the unchanged verified solution with a new instruction; authored pairs are sandbox-verified before use",
            "origin_split": {
                "generated_from_sourced": import_added + variable_added,
                "generated_for_nyxo_code": authored_added,
            },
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
            "v9_parent": {"dataset_version": manifest_v9["dataset_version"], "dataset_id": manifest_v9["dataset_id"]},
            "mbpp": {
                "commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "train_problems_verified": len(verified_ids),
                "dev_problems_excluded": 90,
            },
            "human-eval": {"license_spdx": "MIT", "usage": "development split only; never trained"},
            "authored": {"license_spdx": "LicenseRef-Authored-NYXO", "records": authored_added},
        },
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "heldout_suite": "docs/evaluation/phase7_python_heldout_v1.jsonl",
            "method": "normalized 4-word-shingle Jaccard >= 0.6 or exact normalized match against prompt + reference",
            "dropped": len(collision),
            "examples": collision[:10],
        },
        "skipped": dict(sorted(builder.skipped.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v10",
                "output": str(output_dir),
                "new_pairs": len(builder.records),
                "import_adherence": import_added,
                "variable_adherence": variable_added,
                "authored_verified": authored_added,
                "authored_rejected": authored_rejected,
                "contamination_dropped": len(collision),
                "train": {k: train_stats[k] for k in ("records", "tokens", "bytes")},
                "validation": {k: validation_stats[k] for k in ("records", "tokens")},
                "skipped": dict(sorted(builder.skipped.items())),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
