"""Build the Python-only curriculum dataset v1 for NYXO-CODE.

Sources
-------
1. Sourced Python units from corpus v3 (train and validation repository splits).
2. Continuation pairs derived from sourced units: prompt ends at a block-opening
   line, response is the remainder, and the prompt is masked in training.
3. Docstring-derived instruction samples: the real function or class is the
   response and a natural-language instruction is built from its docstring.
4. Authored items from scripts/curriculum_data (levels 1-6, English/Hinglish).

Quality rules
-------------
* One complete syntactic unit per response; EOS is added only after the unit.
* Sourced records keep repository, path, commit and license provenance.
* Authored code is syntax-checked with ast.parse, deduplicated by hash and
  marked origin="generated"; it is never executed (no isolated sandbox exists).
* Prompt tokens are masked in training; records carry split_tokens so the
  masking boundary is auditable.
* Nothing above 254 text tokens is kept: truncation is not allowed.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from curriculum_data import ITEMS  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
CORPUS = ROOT / "studio/workspace/datasets/nyxo-code-corpus-v3-8k"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-python-curriculum-v1-r1"
MAX_TEXT_TOKENS = 254
MAX_CONTINUATION = 12_000
MAX_DOCSTRING_SAMPLES = 2_500
MAX_VALIDATION_SOURCED = 4_000
VALIDATION_PERCENT = 10
INSTRUCTION_TEMPLATE = "### Instruction:\n{instruction}\n### Input:\n{body}### Response:\n"
FENCE = "```python\n{code}\n```\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def instruct(instruction: str, code: str = "") -> str:
    body = FENCE.format(code=code.rstrip()) if code else ""
    return INSTRUCTION_TEMPLATE.format(instruction=instruction.strip(), body=body)


def common_prefix(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def is_validation(sample_id: str) -> bool:
    return int(sha256_text(sample_id)[:8], 16) % 100 < VALIDATION_PERCENT


def roundtrip_ok(tokenizer: NyxoTokenizer, text: str) -> bool:
    """Reject text containing literal special tokens (<code>, </code>), which do
    not survive encode/decode and would silently change the training sequence."""
    return tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)) == text


def make_record(
    *,
    sample_id: str,
    task_type: str,
    level: int | None,
    category: str,
    language: str,
    origin: str,
    prompt: str,
    response: str,
    provenance: dict[str, Any],
    tokenizer: NyxoTokenizer,
    split: str,
    kind: str | None = None,
) -> dict[str, Any] | None:
    text = prompt + response
    if not text.strip():
        return None
    text = text.rstrip("\n") + "\n"
    if prompt and not text.startswith(prompt):
        return None
    if not roundtrip_ok(tokenizer, text):
        return None
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False) if prompt else []
    full_ids = tokenizer.encode(text, add_special_tokens=False)
    split_tokens = common_prefix(prompt_ids, full_ids)
    token_count = len(full_ids)
    if token_count + 2 > MAX_TEXT_TOKENS + 2 or token_count == 0:
        return None
    if split_tokens >= token_count:
        return None
    return {
        "sample_id": sample_id,
        "task_type": task_type,
        "kind": kind,
        "level": level,
        "category": category,
        "language": language,
        "origin": origin,
        "split": split,
        "prompt": prompt,
        "response": response,
        "text": text,
        "prompt_tokens": len(prompt_ids),
        "split_tokens": split_tokens,
        "token_count": token_count,
        "response_tokens": token_count - split_tokens,
        "sha256": sha256_text(text),
        "provenance": provenance,
    }


def corpus_records(path: Path, split: str, cap: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            metadata = record["metadata"]
            if metadata.get("programming_language") != "python":
                continue
            records.append(
                {
                    "text": record["text"],
                    "source_id": record["source_id"],
                    "metadata": metadata,
                }
            )
            if cap is not None and len(records) >= cap:
                break
    return records


def sourced_records(
    rows: list[dict[str, Any]],
    tokenizer: NyxoTokenizer,
    *,
    split: str,
    origin_split: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in rows:
        metadata = row["metadata"]
        text = row["text"]
        if not text.strip():
            continue
        try:
            ast.parse(textwrap.dedent(text))
        except SyntaxError:
            continue
        full = text.rstrip("\n") + "\n"
        if not roundtrip_ok(tokenizer, full):
            continue
        ids = tokenizer.encode(full, add_special_tokens=False)
        if not ids or len(ids) > MAX_TEXT_TOKENS:
            continue
        sample = {
            "sample_id": f"pycur-src:{metadata['unit_sha256'][:16]}:{origin_split}",
            "task_type": "pretrain_code",
            "kind": metadata.get("unit_kind"),
            "level": None,
            "category": "sourced_code",
            "language": "python",
            "origin": "sourced",
            "split": split,
            "prompt": "",
            "response": full,
            "text": full,
            "prompt_tokens": 0,
            "split_tokens": 0,
            "token_count": len(ids),
            "response_tokens": len(ids),
            "sha256": sha256_text(full),
            "provenance": {
                "source_id": row["source_id"],
                "repository_url": metadata.get("repository_url"),
                "license_spdx": metadata.get("license_spdx"),
                "path": metadata.get("path"),
                "commit": metadata.get("commit"),
                "start_line": metadata.get("start_line"),
                "end_line": metadata.get("end_line"),
                "unit_kind": metadata.get("unit_kind"),
                "unit_name": metadata.get("unit_name"),
                "unit_sha256": metadata.get("unit_sha256"),
            },
        }
        output.append(sample)
    return output


def continuation_records(
    sourced: list[dict[str, Any]],
    tokenizer: NyxoTokenizer,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    candidates = sorted(sourced, key=lambda record: record["sha256"])
    for record in candidates:
        if record["split"] != "train":
            continue
        lines = record["text"].splitlines(keepends=True)
        if len(lines) < 3:
            continue
        cut = None
        for index, line in enumerate(lines[:-1], start=1):
            stripped = line.rstrip()
            if stripped.endswith(":") and not stripped.lstrip().startswith("#"):
                prefix = "".join(lines[:index])
                if tokenizer.encode(prefix, add_special_tokens=False):
                    cut = index
                break
        if cut is None:
            continue
        prompt = "".join(lines[:cut])
        response = "".join(lines[cut:])
        if len(response.strip()) < 20:
            continue
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) < 12:
            continue
        sample = make_record(
            sample_id=f"pycur-cont:{record['sha256'][:16]}",
            task_type="continuation",
            level=None,
            category="sourced_continuation",
            language="python",
            origin="derived",
            prompt=prompt,
            response=response,
            provenance=record["provenance"],
            tokenizer=tokenizer,
            split=record["split"],
            kind=record["kind"],
        )
        if sample is not None:
            output.append(sample)
        if len(output) >= MAX_CONTINUATION:
            break
    return output


DOCSTRING_LINE = re.compile(r"\s+")


def _first_sentence(docstring: str, limit: int = 180) -> str:
    cleaned = DOCSTRING_LINE.sub(" ", docstring).strip()
    if not cleaned:
        return ""
    match = re.match(r"(.+?[.!?])(\s|$)", cleaned)
    sentence = match.group(1) if match else cleaned
    return sentence[:limit].strip()


def docstring_records(
    sourced: list[dict[str, Any]],
    tokenizer: NyxoTokenizer,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in sorted(sourced, key=lambda item: item["sha256"]):
        if record["split"] != "train":
            continue
        if record["kind"] not in {"function", "class", "async_function"}:
            continue
        text = record["response"]
        if text[:1].isspace():
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        node = tree.body[-1]
        body = getattr(node, "body", None)
        if not body:
            continue
        first = body[0]
        if not (
            isinstance(first, ast.Expr)
            and isinstance(getattr(first, "value", None), ast.Constant)
            and isinstance(first.value.value, str)
        ):
            continue
        summary = _first_sentence(first.value.value)
        if len(summary.split()) < 3:
            continue
        name = record["provenance"].get("unit_name") or "function"
        if record["kind"] == "class":
            instruction = f"Write a Python class `{name}` that {summary[0].lower() + summary[1:]}"
        else:
            instruction = f"Write a Python function `{name}` that {summary[0].lower() + summary[1:]}"
        prompt = instruct(instruction)
        digest = sha256_text(prompt + text)
        if digest in seen:
            continue
        seen.add(digest)
        sample = make_record(
            sample_id=f"pycur-doc:{digest[:16]}",
            task_type="instruction",
            level=None,
            category="docstring_instruction",
            language="en",
            origin="derived",
            prompt=prompt,
            response=text,
            provenance=record["provenance"] | {"derivation": "docstring"},
            tokenizer=tokenizer,
            split="validation" if is_validation(digest) else "train",
            kind=record["kind"],
        )
        if sample is None:
            continue
        output.append(sample)
        if len(output) >= MAX_DOCSTRING_SAMPLES:
            break
    return output


def authored_records(tokenizer: NyxoTokenizer) -> tuple[list[dict[str, Any]], Counter]:
    output: list[dict[str, Any]] = []
    skipped = Counter()
    seen: set[str] = set()
    for index, item in enumerate(ITEMS):
        kind = item["kind"]
        if kind == "debug":
            instruction = (
                f"{item['instruction']}\n"
                f"The current code fails with: {item['error']}"
            )
            prompt = instruct(instruction, item["buggy"])
            response = item["code"]
            source_text = item["buggy"]
        elif kind == "explain":
            prompt = instruct(item["instruction"], item["input"])
            response = item["explanation"]
            source_text = ""
        else:
            prompt = instruct(item["instruction"], item["input"])
            response = item["code"]
            source_text = item["input"]
        digest = sha256_text(prompt + response)
        if digest in seen:
            skipped["duplicate_primary"] += 1
            continue
        seen.add(digest)
        split = "validation" if is_validation(digest) else "train"
        sample = make_record(
            sample_id=f"pycur-gen:{digest[:16]}",
            task_type=kind,
            level=item["level"],
            category=item["category"],
            language=item["language"],
            origin="generated",
            prompt=prompt,
            response=response,
            provenance={
                "authoring": "nyxo-python-curriculum-v1",
                "item_index": index,
                "validated": "ast.parse" if kind != "explain" else "text_only",
                "executed": False,
            },
            tokenizer=tokenizer,
            split=split,
            kind=kind,
        )
        if sample is None:
            skipped[f"too_long_{kind}"] += 1
        else:
            output.append(sample)

        if kind != "explain" and item["explanation"]:
            if kind == "debug":
                explain_prompt = instruct(
                    "Explain the bug in this Python code and why the fix works.",
                    item["buggy"],
                )
            else:
                explain_prompt = instruct("Explain this Python solution.", response)
            explain_digest = sha256_text(explain_prompt + item["explanation"])
            if explain_digest not in seen:
                seen.add(explain_digest)
                explain_split = "validation" if is_validation(explain_digest) else "train"
                explain_sample = make_record(
                    sample_id=f"pycur-gen:{explain_digest[:16]}",
                    task_type="explanation",
                    level=item["level"],
                    category=item["category"],
                    language=item["language"],
                    origin="generated",
                    prompt=explain_prompt,
                    response=item["explanation"],
                    provenance={
                        "authoring": "nyxo-python-curriculum-v1",
                        "item_index": index,
                        "derived_from": "explanation",
                        "validated": "text_only",
                        "executed": False,
                    },
                    tokenizer=tokenizer,
                    split=explain_split,
                    kind="explanation",
                )
                if explain_sample is None:
                    skipped["explanation_too_long"] += 1
                else:
                    output.append(explain_sample)
    return output, skipped


def check_records(records: list[dict[str, Any]], authored_total: int) -> dict[str, Any]:
    failures: list[str] = []
    codes = 0
    for record in records:
        if not record["text"].endswith("\n"):
            failures.append(f"{record['sample_id']}:missing_final_newline")
        if record["prompt"] and not record["text"].startswith(record["prompt"]):
            failures.append(f"{record['sample_id']}:prompt_not_prefix")
        if not 0 <= record["split_tokens"] < record["token_count"]:
            failures.append(f"{record['sample_id']}:bad_split")
        if record["token_count"] + 2 > 256:
            failures.append(f"{record['sample_id']}:too_long")
        if record["response"].strip() in {"", "```", "```python"}:
            failures.append(f"{record['sample_id']}:empty_response")
        if record["task_type"] in {"exercise", "test", "debug", "project", "instruction"}:
            try:
                ast.parse(record["response"])
                codes += 1
            except SyntaxError:
                failures.append(f"{record['sample_id']}:invalid_response_code")
    hashes = [(record["sha256"], record["task_type"]) for record in records]
    if len(hashes) != len(set(hashes)):
        failures.append("duplicate_text")
    if authored_total < 200:
        failures.append("authored_items_below_200")
    return {
        "records_checked": len(records),
        "code_responses_parsed": codes,
        "failure_count": len(failures),
        "failures": failures[:50],
        "passed": not failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--no-authored", action="store_true")
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected 8K tokenizer, found {tokenizer.vocab_size}")

    print(json.dumps({"event": "loading_corpus"}), flush=True)
    train_rows = corpus_records(args.corpus / "train.jsonl", "train")
    validation_rows = corpus_records(
        args.corpus / "validation.jsonl", "validation", cap=MAX_VALIDATION_SOURCED
    )
    print(
        json.dumps({"event": "corpus_loaded", "train": len(train_rows), "validation": len(validation_rows)}),
        flush=True,
    )

    sourced_train = sourced_records(train_rows, tokenizer, split="train", origin_split="train")
    sourced_validation = sourced_records(
        validation_rows, tokenizer, split="validation", origin_split="validation"
    )
    continuations = continuation_records(sourced_train, tokenizer)
    docstrings = docstring_records(sourced_train, tokenizer)
    authored, skipped = authored_records(tokenizer)

    records: list[dict[str, Any]] = [
        *sourced_train,
        *sourced_validation,
        *continuations,
        *docstrings,
        *authored,
    ]
    # Keep the first occurrence of identical text; authored items come last so
    # sourced and derived data win deterministically.
    unique: list[dict[str, Any]] = []
    seen_text: set[tuple[str, str]] = set()
    for record in records:
        key = (record["sha256"], record["task_type"])
        if key in seen_text:
            skipped["duplicate_text"] += 1
            continue
        seen_text.add(key)
        unique.append(record)
    records = unique

    checks = check_records(records, len(ITEMS))
    if not checks["passed"]:
        print(json.dumps({"event": "checks_failed", "checks": checks}, ensure_ascii=False), flush=True)
        return 1

    args.output.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Any] = {}
    splits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        splits[record["split"]].append(record)
    for split, rows in splits.items():
        rows.sort(key=lambda record: record["sample_id"])
        path = args.output / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        artifacts[f"{split}.jsonl"] = {
            "records": len(rows),
            "tokens": sum(row["token_count"] for row in rows),
            "bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }

    def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "records": len(rows),
            "tokens": sum(row["token_count"] for row in rows),
            "by_task_type": dict(Counter(row["task_type"] for row in rows)),
            "by_level": dict(Counter(str(row["level"]) for row in rows)),
            "by_origin": dict(Counter(row["origin"] for row in rows)),
            "by_language": dict(Counter(row["language"] for row in rows)),
            "mean_tokens": round(sum(row["token_count"] for row in rows) / len(rows), 2),
            "median_tokens": sorted(row["token_count"] for row in rows)[len(rows) // 2],
            "max_tokens": max(row["token_count"] for row in rows),
            "continuation_share": round(
                sum(1 for row in rows if row["task_type"] == "continuation") / len(rows), 4
            ),
        }

    dataset_id = sha256_text(
        "|".join(f"{name}:{info['sha256']}" for name, info in sorted(artifacts.items()))
    )[:32]
    manifest = {
        "schema_version": 1,
        "dataset_version": args.output.name,
        "dataset_id": dataset_id,
        "manifest_id": sha256_text(dataset_id)[:32],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Python-only specialization curriculum for NYXO-CODE (levels 1-6)",
        "owner_approval_reference": "nyxo-owner-python-first-2026-11-07",
        "approved_for_training": True,
        "context_tokens": 256,
        "max_text_tokens": MAX_TEXT_TOKENS,
        "eos_policy": "one EOS after a complete response; prompt tokens masked",
        "masking": "split_tokens marks the first response token; targets before it are masked",
        "authored_items": len(ITEMS),
        "authored_records": len(authored),
        "skipped": dict(skipped),
        "checks": checks,
        "splits": {split: summary(rows) for split, rows in sorted(splits.items())},
        "sources": {
            "sourced_corpus": "nyxo-code-corpus-v3-8k",
            "sourced_git": "studio/workspace/datasets/nyxo-code-corpus-v3-8k",
            "authored": "scripts/curriculum_data",
        },
        "artifacts": artifacts,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "event": "built",
                "dataset_id": dataset_id,
                "output": str(args.output),
                "splits": {split: info["records"] for split, info in artifacts.items()},
                "tokens": {split: info["tokens"] for split, info in artifacts.items()},
                "skipped": dict(skipped),
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
