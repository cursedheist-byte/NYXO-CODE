"""Build Python corpus v12: v11 with exact function names added to nameless task prompts.

Cycle 15/16 failure analysis: 1 of 39 frozen-benchmark tasks produced the required
name, and 29 of 34 failures are semantic test failures where the tests import a
name the model never defines. Of the 3,624 verified task pairs in v11, only 1,820
state the function name in the prompt; the other 1,804 are MBPP-style "Write a
python function to ..." rows with no name.

v12 keeps every byte of v11 except the prompt of those nameless task pairs. The
name is taken from the pair's own sandbox-verified solution, never from a test
suite, so the response code and its provenance are unchanged. No held-out,
benchmark or HumanEval task is added or rewritten.
"""

from __future__ import annotations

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

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
V11 = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v11"
OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v12"
HELDOUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"
BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"

DEF_RE = re.compile(r"\bdef\s+([A-Za-z_]\w*)")
WRITE_PY = "Write a python function "
WRITE_PY2 = "Write a Python function "
WRITE = "Write a function "


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalized_instruction(prompt: str) -> str:
    body = prompt
    if "### Instruction:" in body:
        body = body.split("### Instruction:", 1)[1]
    for marker in ("### Input:", "### Response:"):
        if marker in body:
            body = body.split(marker, 1)[0]
    return re.sub(r"\s+", " ", normalize_newlines(body)).strip().lower()


def add_name(instruction: str, name: str) -> str | None:
    for prefix in (WRITE_PY, WRITE_PY2):
        if instruction.startswith(prefix):
            rest = instruction[len(prefix):]
            if rest.startswith("named "):
                return None
            return f"Write a Python function named `{name}` {rest}"
    if instruction.startswith(WRITE):
        rest = instruction[len(WRITE):]
        if rest.startswith("named "):
            return None
        return f"Write a Python function named `{name}` {rest}"
    return None


def protect(texts: set[str], instruction: str) -> bool:
    return re.sub(r"\s+", " ", instruction).strip().lower() in texts


def heldout_instructions() -> set[str]:
    values = set()
    for path in (HELDOUT,):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            prompt = record.get("prompt") or ""
            if prompt:
                values.add(normalized_instruction(prompt))
    if BENCHMARK.exists():
        for task in json.loads(BENCHMARK.read_text(encoding="utf-8")).get("tasks", []):
            prompt = task.get("prompt") or ""
            if prompt:
                values.add(normalized_instruction(prompt))
    return values


def main() -> None:
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    skipped_examples = []
    protected_hits = []
    protected = heldout_instructions()
    seen: set[tuple[str, str]] = set()
    lines_out = []

    with (V11 / "train.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("pool") != "task_pairs":
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                continue
            prompt = record["prompt"]
            if DEF_RE.search(prompt):
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                stats["already_named"] += 1
                continue
            match = DEF_RE.search(record["response"])
            if not match:
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                stats["no_def_in_response"] += 1
                continue
            name = match.group(1)
            if "### Instruction:" not in prompt:
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                stats["no_instruction_header"] += 1
                continue
            head, tail = prompt.split("### Instruction:", 1)
            instruction, after = tail.split("\n###", 1)
            after = "\n###" + after
            rewritten = add_name(instruction.strip(), name)
            if rewritten is None:
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                stats["pattern_missed"] += 1
                if len(skipped_examples) < 8:
                    skipped_examples.append(instruction.strip()[:120])
                continue
            if protect(protected, rewritten):
                protected_hits.append(record["sample_id"])
                stats["protected_collision"] += 1
                continue

            new_prompt = normalize_newlines(f"{head}### Instruction:\n{rewritten}{after}")
            if not new_prompt.endswith("\n"):
                new_prompt += "\n"
            response = record["response"]
            text = (new_prompt + response).rstrip("\n") + "\n"
            ids = tokenizer.encode(text, add_special_tokens=True)
            if len(ids) > 512:
                lines_out.append(line if line.endswith("\n") else line + "\n")
                seen.add((record["sha256"], record["task_type"]))
                stats["length_overflow"] += 1
                continue
            ids = ids[1:-1]
            prompt_len = len(tokenizer.encode(new_prompt, add_special_tokens=False))
            digest = sha256_text(text)
            key = (digest, record["task_type"])
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)

            provenance = dict(record["provenance"])
            provenance["name_injection"] = {
                "function": name,
                "method": "prompt rewritten from the pair's own sandbox-verified solution def",
                "response_unchanged": True,
            }
            provenance["derivation"] = (
                str(provenance.get("derivation", "")) + "; v12 adds the verified function name to the instruction"
            ).strip("; ")
            record.update(
                {
                    "sample_id": f"{record['sample_id']}:named",
                    "prompt": new_prompt,
                    "text": text,
                    "prompt_tokens": prompt_len,
                    "token_count": len(ids),
                    "response_tokens": len(ids) - prompt_len,
                    "sha256": digest,
                    "provenance": provenance,
                }
            )
            lines_out.append(json.dumps(record, ensure_ascii=False) + "\n")
            stats["name_injected"] += 1

    train_path = OUTPUT / "train.jsonl"
    validation_path = OUTPUT / "validation.jsonl"
    dev_path = OUTPUT / "dev.jsonl"
    with train_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines_out)
    validation_path.write_bytes((V11 / "validation.jsonl").read_bytes())
    dev_path.write_bytes((V11 / "dev.jsonl").read_bytes())

    def file_stats(path: Path) -> dict:
        records = tokens = 0
        for line in path.read_text(encoding="utf-8").splitlines():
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

    train_stats = file_stats(train_path)
    validation_stats = file_stats(validation_path)
    parent = json.loads((V11 / "manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "approved_for_training": True,
        "schema_version": 1,
        "dataset_version": "nyxo-code-python-corpus-v12",
        "dataset_id": hashlib.sha256((train_stats["sha256"] + validation_stats["sha256"]).encode("utf-8")).hexdigest()[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent": {
            "dataset_version": parent["dataset_version"],
            "dataset_id": parent["dataset_id"],
            "train_sha256": parent["artifacts"]["train.jsonl"]["sha256"],
            "validation_sha256": parent["artifacts"]["validation.jsonl"]["sha256"],
        },
        "purpose": "v11 with the verified function name added to nameless verified task instructions",
        "context_tokens": 512,
        "max_text_tokens": 510,
        "eos_policy": "one EOS after a complete record; prompt tokens masked",
        "tokenizer_version": "phase7-8k-v1",
        "pools": parent.get("pools", {}),
        "name_injection": {
            "pairs_with_name": stats["already_named"],
            "pairs_rewritten": stats["name_injected"],
            "pairs_without_def": stats["no_def_in_response"],
            "pattern_misses": stats["pattern_missed"],
            "length_overflow_reverted": stats["length_overflow"],
            "max_text_tokens_checked": "rewritten records whose BOS+text+EOS exceeds 512 keep the v11 prompt",
            "pattern_miss_examples": skipped_examples,
            "protected_collisions": protected_hits[:10],
            "method": "instruction rewritten with the response's own def name; response bytes unchanged; token counts recomputed",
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
            "heldout_suite": "docs/evaluation/phase7_python_heldout_v1.jsonl",
            "method": "v11 screening inherited; rewritten instructions checked for exact normalized equality with benchmark and held-out prompts",
            "dropped": len(protected_hits),
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "corpus_v12",
                "output": str(OUTPUT),
                "records": train_stats["records"],
                "tokens": train_stats["tokens"],
                "dataset_id": manifest["dataset_id"],
                "name_injection": manifest["name_injection"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
