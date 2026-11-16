"""Build Python corpus v11: corpus v10 plus exact-name and strict-import pairs.

Cycle 11 moved every held-out split (HumanEval 5 -> 7 of 164, authored 2 -> 4 of
48, suite 7 -> 11 of 302) but left the frozen benchmark at 2 of 39 functional.
The dominant benchmark failure is name adherence: the tests call a name the
response does not define (``fizzBuzz`` instead of ``fizzbuzz``, a helper name
instead of the requested function, or no function at all). v11 keeps the v10
mixture byte-for-byte and adds:

1. ``name_adherence``: verified MBPP train solutions whose function name is not
   lowercase snake_case, rewritten to a snake_case name in both the code and
   the tests, re-executed in the WSL2 sandbox, and only kept when they pass.
2. ``exact_name``: verified MBPP train solutions whose name is already
   snake_case, re-rendered with an instruction that requires that exact name.
   Response code is unchanged, so no re-verification is needed.
3. ``strict_import``: verified solutions that import a standard-library module,
   re-rendered with an instruction that requires the import statement, and
   re-executed with an empty prelude so the import cannot come from elsewhere.
4. ``authored``: 70 newly authored fundamentals/function/unnamed/import tasks
   from ``training_tasks_v11``, sandbox-verified before they enter the corpus.

Response code is never rewritten into a different program: names are renamed
consistently in code and tests and the result is executed, authored responses
are NYXO-authored. MBPP dev ids 511-600, HumanEval, the frozen benchmark and
the 322-task held-out suite are never trained on. The v10 train/validation/dev
files are carried forward byte-for-byte.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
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
from build_python_corpus_v10 import (  # noqa: E402
    IMPORT_MODULES,
    NEAR_DUPLICATE_THRESHOLD,
    collides,
    heldout_texts,
)
from training_tasks_v11 import TASKS as AUTHORED  # noqa: E402
from verify_short_tasks import build_workspace, run_sandbox  # noqa: E402

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V10 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v10"
EXTERNAL = ROOT / "studio/workspace/external"
MBPP = EXTERNAL / "mbpp/mbpp.jsonl"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v11"
WORKSPACE = ROOT / "studio/workspace/corpus_v11_sandbox"
SNAKE_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")
MAX_NAME_VARIANTS = 250
MAX_EXACT_NAME_VARIANTS = 250
MAX_STRICT_IMPORT_VARIANTS = 160
EXACT_NAME_SEED = 1207


def snake_case(name: str) -> str:
    step = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    step = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", "_", step)
    step = re.sub(r"_+", "_", step).strip("_").lower()
    return step or name.lower()


def rename_word(text: str, old: str, new: str) -> str:
    return re.sub(rf"(?<![\w]){re.escape(old)}(?![\w])", new, text)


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


def sandbox_verify(tasks: list[dict]) -> dict[str, dict]:
    if not tasks:
        return {}
    build_workspace(WORKSPACE, tasks)
    return run_sandbox(WORKSPACE, "Ubuntu-24.04")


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
    results = sandbox_verify(sandbox_tasks)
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
    manifest_v10 = json.loads((V10 / "manifest.json").read_text(encoding="utf-8"))
    bench = benchmark_texts()
    heldout = heldout_texts()
    verified_ids = load_verified_mbpp_train().intersection(range(11, 511)) | load_verified_mbpp_train().intersection(range(601, 975))
    rows = [
        json.loads(line)
        for line in MBPP.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    name_candidates: list[dict] = []
    exact_candidates: list[dict] = []
    strict_candidates: list[dict] = []
    for row in rows:
        task_id = int(row["task_id"])
        if task_id not in verified_ids:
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
        example_block = "\n".join(["Examples:", *examples])
        modules = imported_modules(code)
        entry = {
            "task_id": task_id,
            "name": name,
            "args": args,
            "code": code,
            "description": description,
            "examples": example_block,
            "modules": modules,
            "prelude": row.get("test_setup_code") or "",
            "tests": [str(test) for test in (row.get("test_list") or [])],
            "text": row.get("text") or "",
        }
        if not SNAKE_NAME.match(name):
            renamed = snake_case(name)
            if renamed != name and SNAKE_NAME.match(renamed):
                name_candidates.append({**entry, "renamed": renamed})
        else:
            exact_candidates.append(entry)
        if modules:
            strict_candidates.append(entry)

    sandbox_tasks = []
    for entry in name_candidates:
        renamed_code = rename_word(entry["code"], entry["name"], entry["renamed"])
        renamed_tests = [rename_word(test, entry["name"], entry["renamed"]) for test in entry["tests"]]
        if f"def {entry['renamed']}" not in renamed_code:
            continue
        entry["renamed_code"] = renamed_code
        entry["renamed_tests"] = renamed_tests
        sandbox_tasks.append(
            {
                "task_id": f"name_{entry['task_id']}",
                "solution": renamed_code,
                "prelude": entry["prelude"],
                "tests": renamed_tests,
            }
        )
    strict_tasks = [
        {
            "task_id": f"strict_{entry['task_id']}",
            "solution": entry["code"],
            "prelude": "",
            "tests": entry["tests"],
        }
        for entry in strict_candidates[:MAX_STRICT_IMPORT_VARIANTS]
    ]
    results = sandbox_verify(sandbox_tasks + strict_tasks)
    name_verified = [entry for entry in name_candidates if (results.get(f"name_{entry['task_id']}") or {}).get("passed")]
    strict_verified = [
        entry
        for entry in strict_candidates[:MAX_STRICT_IMPORT_VARIANTS]
        if (results.get(f"strict_{entry['task_id']}") or {}).get("passed")
    ]
    name_rejected = [
        {
            "task_id": entry["task_id"],
            "stage": (results.get(f"name_{entry['task_id']}") or {}).get("stage"),
            "error": ((results.get(f"name_{entry['task_id']}") or {}).get("error") or "")[:200],
        }
        for entry in name_candidates
        if not (results.get(f"name_{entry['task_id']}") or {}).get("passed")
    ][:20]

    rng = random.Random(EXACT_NAME_SEED)
    rng.shuffle(exact_candidates)
    exact_candidates = exact_candidates[:MAX_EXACT_NAME_VARIANTS]

    builder = Builder(tokenizer, DEFAULT_OUTPUT)
    collision: list[dict] = []
    stats: Counter = Counter()

    for entry in name_verified[:MAX_NAME_VARIANTS]:
        renamed_examples = rename_word(entry["examples"], entry["name"], entry["renamed"])
        instruction = "\n".join(
            [
                f"Write a Python function `{entry['renamed']}` with the signature "
                f"`def {entry['renamed']}({entry['args']}):`.",
                "Use exactly that function name.",
                *(["Import the modules you need."] if entry["modules"] else []),
                entry["description"],
                renamed_examples,
            ]
        )
        prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
        hit = contaminated(instruction + "\n" + entry["renamed_code"], bench) or collides(
            prompt + entry["renamed_code"], heldout
        )
        if hit:
            collision.append({"sample_id": f"pyv11-name:{entry['task_id']}", "match": hit})
            continue
        if builder.add(
            sample_id=f"pyv11-name:{entry['task_id']}",
            task_type="verified_short_task",
            pool="task_pairs",
            category="verified_short_task",
            level=3,
            prompt=prompt,
            response=entry["renamed_code"],
            provenance={
                "source": "google-research/google-research/mbpp",
                "dataset_commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "row": entry["task_id"],
                "verification": "snake_case-renamed solution passed the renamed tests in the WSL2 sandbox",
                "derivation": f"function name {entry['name']} -> {entry['renamed']} in code and tests; behaviour unchanged",
                "parent_sample_id": f"pyv9-mbpp:{entry['task_id']}",
            },
            split="train",
            origin="generated_from_sourced",
        ):
            stats["name_adherence"] += 1

    for entry in exact_candidates:
        instruction = "\n".join(
            [
                f"Write a Python function `{entry['name']}` with the signature "
                f"`def {entry['name']}({entry['args']}):`.",
                "The function must be named exactly that; do not rename it.",
                *(["Import the modules you need."] if entry["modules"] else []),
                entry["description"],
                entry["examples"],
            ]
        )
        prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
        hit = contaminated(instruction + "\n" + entry["code"], bench) or collides(prompt + entry["code"], heldout)
        if hit:
            collision.append({"sample_id": f"pyv11-exact:{entry['task_id']}", "match": hit})
            continue
        if builder.add(
            sample_id=f"pyv11-exact:{entry['task_id']}",
            task_type="verified_short_task",
            pool="task_pairs",
            category="verified_short_task",
            level=3,
            prompt=prompt,
            response=entry["code"],
            provenance={
                "source": "google-research/google-research/mbpp",
                "dataset_commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "row": entry["task_id"],
                "verification": "canonical solution passed its own tests in the WSL2 sandbox",
                "derivation": "instruction adds an exact-name requirement; response code unchanged",
                "parent_sample_id": f"pyv9-mbpp:{entry['task_id']}",
            },
            split="train",
            origin="generated_from_sourced",
        ):
            stats["exact_name"] += 1

    for entry in strict_verified[:MAX_STRICT_IMPORT_VARIANTS]:
        instruction = "\n".join(
            [
                f"Write a Python function `{entry['name']}` with the signature "
                f"`def {entry['name']}({entry['args']}):`.",
                "Use exactly that function name.",
                "Include every import statement the solution needs; no imports are provided.",
                entry["description"],
                entry["examples"],
            ]
        )
        prompt = f"### Instruction:\n{instruction}\n### Input:\n### Response:\n"
        hit = contaminated(instruction + "\n" + entry["code"], bench) or collides(prompt + entry["code"], heldout)
        if hit:
            collision.append({"sample_id": f"pyv11-import:{entry['task_id']}", "match": hit})
            continue
        if builder.add(
            sample_id=f"pyv11-import:{entry['task_id']}",
            task_type="verified_short_task",
            pool="task_pairs",
            category="verified_short_task",
            level=3,
            prompt=prompt,
            response=entry["code"],
            provenance={
                "source": "google-research/google-research/mbpp",
                "dataset_commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "row": entry["task_id"],
                "verification": "solution passed its tests with an empty prelude in the WSL2 sandbox",
                "derivation": "instruction requires the import statement; response code unchanged",
                "parent_sample_id": f"pyv9-mbpp:{entry['task_id']}",
            },
            split="train",
            origin="generated_from_sourced",
        ):
            stats["strict_import"] += 1

    authored_verified, authored_rejected = verified_authored()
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
            stats[f"authored_{task['kind']}"] += 1

    output_dir = DEFAULT_OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    dev_path = output_dir / "dev.jsonl"
    with train_path.open("wb") as handle:
        handle.write((V10 / "train.jsonl").read_bytes())
        for record in builder.records:
            handle.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    validation_path.write_bytes((V10 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V10 / "dev.jsonl").read_bytes())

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
        "dataset_version": "nyxo-code-python-corpus-v11",
        "dataset_id": hashlib.sha256(
            (train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")
        ).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": manifest_v10["dataset_version"],
            "dataset_id": manifest_v10["dataset_id"],
            "train_sha256": manifest_v10["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": manifest_v10["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "Python corpus adding exact-name, renamed-name and strict-import pairs after cycle 11",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": {
            "new_task_pairs": len(builder.records),
            "inherited_v10": manifest_v10["artifacts"]["train.jsonl"]["records"],
        },
        "new_pairs": {
            "name_adherence_candidates": len(name_candidates),
            "name_adherence_verified": len(name_verified),
            "name_adherence_added": stats["name_adherence"],
            "name_adherence_rejected_examples": name_rejected,
            "exact_name_added": stats["exact_name"],
            "strict_import_verified": len(strict_verified),
            "strict_import_added": stats["strict_import"],
            "authored_verified": len(authored_verified),
            "authored_rejected": authored_rejected,
            "by_kind": dict(sorted(stats.items())),
            "method": "MBPP pairs reuse verified solutions with a new instruction; renamed pairs are re-executed in the sandbox; authored pairs are sandbox-verified before use",
            "origin_split": {
                "generated_from_sourced": stats["name_adherence"]
                + stats["exact_name"]
                + stats["strict_import"],
                "generated_for_nyxo_code": len(authored_verified),
            },
        },
        "artifacts": {
            "train.jsonl": train_stats,
            "validation.jsonl": validation_stats,
            "dev.jsonl": {
                "bytes": dev_path.stat().st_size,
                "records": sum(
                    1 for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()
                ),
                "sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
            },
        },
        "external_sources": {
            "v10_parent": {
                "dataset_version": manifest_v10["dataset_version"],
                "dataset_id": manifest_v10["dataset_id"],
            },
            "mbpp": {
                "commit": "0eebfd403ba438bfd14cb70b9b24a7745c997083",
                "license_spdx": "CC-BY-4.0",
                "train_problems_verified": len(verified_ids),
                "dev_problems_excluded": 90,
            },
            "human-eval": {"license_spdx": "MIT", "usage": "development split only; never trained"},
            "authored": {"license_spdx": "LicenseRef-Authored-NYXO", "records": len(authored_verified)},
        },
        "contamination": {
            "benchmark": "docs/evaluation/phase7_python_benchmark.json",
            "heldout_suite": "docs/evaluation/phase7_python_heldout_v1.jsonl",
            "method": "normalized 4-word-shingle Jaccard >= 0.6 or exact normalized match against prompt + reference",
            "threshold": NEAR_DUPLICATE_THRESHOLD,
            "dropped": len(collision),
            "examples": collision[:10],
        },
        "skipped": dict(sorted(builder.skipped.items())),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v11",
                "output": str(output_dir),
                "new_pairs": len(builder.records),
                "name_adherence": stats["name_adherence"],
                "exact_name": stats["exact_name"],
                "strict_import": stats["strict_import"],
                "authored_verified": len(authored_verified),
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
