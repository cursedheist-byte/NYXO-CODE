"""Per-register analysis of a Hindi/Hinglish prediction file.

``scripts/evaluate_modern.py`` reports the Hindi suite's syntax validity and
non-empty rate per register, but the question the Hindi suite exists to answer
is not "does it parse" - it is **"does the model write in the register it was
asked for"**. Three measurements answer that, and none of them is in the
functional score:

* **Devanagari share** - the fraction of the completion's tokens that are
  Devanagari. A model that answers a Hindi prompt in English has a Devanagari
  share of zero, however correct its code is. This is the measurement that
  says whether the v3 vocabulary and the Hindi corpus are actually reaching
  the weights.
* **Identifier honouring** - the suite states the function the test calls in
  the prompt, in the prompt's own register (``count_vowels(text)`` appears in
  the English, Devanagari and Hinglish prompts alike). A completion that
  defines that name is obeying the instruction; one that invents a name is
  not, no matter how good the body is.
* **Length and repetition** - per register, so a register that collapses to an
  empty or a repeated-line completion is visible as such rather than hidden
  inside an average.

Usage::

    .venv/Scripts/python.exe scripts/analyse_hindi_registers.py \
        --predictions docs/evaluation/phase9-v3-step1000_hindi_predictions.json \
        --tokenizer configs/tokenizer/phase9_byte_level_bpe_32k_v3 \
        --output docs/evaluation/phase9-v3-step1000_hindi_registers.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402

DEVANAGARI = re.compile(r"[\u0900-\u097f]")

#: How each language spells a function definition. The identifier metric is
#: only meaningful where a function has a name to get wrong, so a language
#: without a pattern here is reported as *not applicable* rather than as a
#: failure - the same rule the MultiPL-E harness follows for a language with
#: no executable toolchain.
DEFINITION_PATTERNS: dict[str, tuple[str, ...]] = {
    "python": (r"def\s+{name}\s*\(", r"class\s+{name}\b"),
    "javascript": (r"function\s+{name}\s*\(", r"(?:const|let|var)\s+{name}\s*="),
    "typescript": (r"function\s+{name}\s*\(", r"(?:const|let|var)\s+{name}\s*="),
    "php": (r"function\s+{name}\s*\(",),
    "go": (r"func\s+{name}\s*\(",),
    "rust": (r"fn\s+{name}\s*\(",),
    "bash": (r"function\s+{name}\b", r"{name}\s*\(\)\s*\{{"),
    "powershell": (r"function\s+{name}\b",),
    "c": (r"{name}\s*\([^)]*\)\s*\{{",),
    "cpp": (r"{name}\s*\([^)]*\)\s*\{{",),
    "csharp": (r"{name}\s*\([^)]*\)\s*\{{",),
    "java": (r"{name}\s*\([^)]*\)\s*\{{",),
}


def devanagari_share(text: str, tokenizer: NyxoTokenizer) -> tuple[int, int]:
    """(tokens containing Devanagari, tokens examined)."""

    pieces = tokenizer.encode(text)
    total = len(pieces)
    if not total:
        return 0, 0
    hits = 0
    for piece in pieces:
        try:
            surface = tokenizer.decode([piece])
        except Exception:  # pragma: no cover - decoder diagnostics only
            surface = ""
        if DEVANAGARI.search(surface):
            hits += 1
    return hits, total


def states_identifier(task: dict) -> bool:
    """Whether the task's own prompt names the identifier it expects.

    This is the applicability test for the identifier metric, and it is
    prompt-driven rather than language-driven because the two do not agree:
    the SQL, HTML and CSS tasks name nothing, and the bash task is a script
    whose entry point is a label rather than a function name. A task that
    states no identifier cannot be failed for not reproducing it, so it is
    excluded from the denominator instead.
    """

    name = task.get("entry_point")
    prompt = task.get("prompt") or ""
    return bool(name) and name in prompt


def defines_entry_point(code: str, language: str | None, name: str | None) -> bool | None:
    """Whether ``code`` defines the function ``name``.

    ``None`` means the question does not apply - the language has no
    definition form this instrument knows - so the task is excluded from the
    denominator instead of being counted as a failure.
    """

    if not name:
        return None
    patterns = DEFINITION_PATTERNS.get((language or "").lower())
    if not patterns:
        return None
    for pattern in patterns:
        if re.search(pattern.format(name=re.escape(name)), code):
            return True
    return False


def analyse(
    predictions: dict, tokenizer: NyxoTokenizer, tasks: dict[str, dict]
) -> dict:
    records = predictions["checkpoints"][0]["records"]
    per_register: dict[str, dict] = {}
    entries: list[dict] = []

    for record in records:
        task = tasks.get(record["task_id"], {})
        register = task.get("register", "unknown")
        entry_point = task.get("entry_point")
        code = record.get("code") or ""
        hits, total = devanagari_share(code, tokenizer)
        honoured = (
            defines_entry_point(code, task.get("language"), entry_point)
            if states_identifier(task)
            else None
        )
        bucket = per_register.setdefault(
            register,
            {
                "tasks": 0,
                "syntax_valid": 0,
                "non_empty": 0,
                "defines_entry_point": 0,
                "identifier_not_applicable": 0,
                "has_devanagari": 0,
                "devanagari_tokens": 0,
                "total_tokens": 0,
                "generated_tokens": 0,
                "repeated_line_over_10pct": 0,
            },
        )
        bucket["tasks"] += 1
        bucket["syntax_valid"] += 1 if record.get("syntax_valid") else 0
        bucket["non_empty"] += 1 if record.get("non_empty") else 0
        if honoured is None:
            bucket["identifier_not_applicable"] += 1
        else:
            bucket["defines_entry_point"] += 1 if honoured else 0
        bucket["has_devanagari"] += 1 if hits else 0
        bucket["devanagari_tokens"] += hits
        bucket["total_tokens"] += total
        bucket["generated_tokens"] += record.get("generated_tokens", 0)
        bucket["repeated_line_over_10pct"] += (
            1 if (record.get("repeated_line_rate") or 0) > 0.1 else 0
        )
        entries.append(
            {
                "task_id": record["task_id"],
                "register": register,
                "language": task.get("language"),
                "entry_point": entry_point,
                "defines_entry_point": honoured,
                "devanagari_tokens": hits,
                "total_tokens": total,
                "generated_tokens": record.get("generated_tokens", 0),
                "syntax_valid": record.get("syntax_valid"),
                "non_empty": record.get("non_empty"),
                "first_line": code.strip().splitlines()[0][:120] if code.strip() else "",
            }
        )

    summary = {}
    for register, bucket in per_register.items():
        tasks_count = bucket["tasks"] or 1
        applicable = bucket["tasks"] - bucket["identifier_not_applicable"]
        summary[register] = {
            "tasks": bucket["tasks"],
            "syntax_valid": bucket["syntax_valid"],
            "non_empty": bucket["non_empty"],
            "defines_entry_point": bucket["defines_entry_point"],
            "identifier_applicable": applicable,
            "identifier_not_applicable": bucket["identifier_not_applicable"],
            "identifier_honour_rate": round(
                bucket["defines_entry_point"] / applicable, 4
            ),
            "completions_with_devanagari": bucket["has_devanagari"],
            "devanagari_completion_rate": round(
                bucket["has_devanagari"] / tasks_count, 4
            ),
            "devanagari_token_share": round(
                bucket["devanagari_tokens"] / bucket["total_tokens"], 4
            )
            if bucket["total_tokens"]
            else 0.0,
            "mean_generated_tokens": round(bucket["generated_tokens"] / tasks_count, 2),
            "repeated_line_over_10pct": bucket["repeated_line_over_10pct"],
        }

    return {
        "suite": predictions.get("suite"),
        "checkpoint": predictions.get("checkpoints", [{}])[0].get("path"),
        "decoding": predictions.get("decoding"),
        "by_register": summary,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "docs/evaluation/hindi_benchmark.json",
    )
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    predictions = json.loads(args.predictions.read_text(encoding="utf-8"))
    suite = json.loads(args.tasks.read_text(encoding="utf-8"))
    tasks = {task["task_id"]: task for task in suite["tasks"]}

    report = analyse(predictions, tokenizer, tasks)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report["by_register"], indent=2, ensure_ascii=False))
    print(f"written {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
