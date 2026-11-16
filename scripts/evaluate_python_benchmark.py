"""Evaluate Python checkpoints on the frozen Phase 7 Python benchmark.

Functional pass rate is reported as unavailable: no isolated sandbox is
installed, and generated code is never executed on the host. Syntax checks use
`ast.parse` only; no generated code is run.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.model.generation import generate_ids  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
TASKS_PATH = ROOT / "docs/evaluation/phase7_python_benchmark.json"
OUTPUT = ROOT / "docs/evaluation/phase7_python_benchmark_results.json"
MAX_NEW_TOKENS = 120
FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)


def _rate(values: list[bool | None]) -> dict[str, Any]:
    checked = [value for value in values if value is not None]
    passed = sum(1 for value in checked if value)
    return {
        "checked": len(checked),
        "passed": passed,
        "rate": round(passed / len(checked), 4) if checked else None,
    }


def _strip_fence(text: str) -> str:
    match = FENCE.search(text)
    return match.group(1) if match else text


def _syntax_ok(source: str) -> bool:
    try:
        ast.parse(source)
        return True
    except (SyntaxError, ValueError):
        return False


def repetition_stats(text: str) -> dict[str, Any]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    unique = len(set(lines))
    return {
        "lines": len(lines),
        "unique_line_rate": round(unique / len(lines), 4) if lines else None,
        "repeated_line_rate": round(1 - unique / len(lines), 4) if lines else None,
    }


@torch.no_grad()
def evaluate_checkpoint(
    label: str,
    path: Path,
    tasks: list[dict[str, Any]],
    tokenizer: NyxoTokenizer,
    *,
    add_bos: bool,
    repetition_penalty: float,
    device: torch.device,
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(payload["metadata"]["model_config"])
    context = config.max_sequence_length
    model = DecoderOnlyTransformer(config)
    load_checkpoint(path, model, tokenizer)
    model.to(device).eval()
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    records = []
    started = time.perf_counter()
    for task in tasks:
        prompt_text = task["prompt"]
        if task["mode"] == "completion":
            # Training merges a prompt-final newline with the first continuation
            # token, so a standalone trailing newline token is the model's
            # end-of-record marker. Strip it before encoding; it is whitespace
            # and does not change the task.
            prompt_text = prompt_text.rstrip("\n")
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        if add_bos:
            prompt_ids = [bos, *prompt_ids]
        if len(prompt_ids) > context - 8:
            prompt_ids = prompt_ids[-(context - 8):]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits = model(input_ids).logits[0, -1]
        eos_probability = float(F.softmax(logits, dim=-1)[eos].item())
        first_is_eos = int(torch.argmax(logits).item()) == eos
        budget = min(MAX_NEW_TOKENS, context - len(prompt_ids) - 1)
        generated = generate_ids(
            model,
            input_ids,
            max_new_tokens=budget,
            eos_token_id=eos,
            temperature=0.0,
            repetition_penalty=repetition_penalty,
        )
        raw_ids = generated[0, len(prompt_ids):].tolist()
        immediate_eos = bool(raw_ids) and raw_ids[0] == eos
        new_ids = raw_ids[: raw_ids.index(eos)] if eos in raw_ids else raw_ids
        completion = tokenizer.decode(new_ids)
        code = _strip_fence(completion)
        if task["mode"] == "completion":
            syntax_source = prompt_text + completion
        else:
            syntax_source = code
        expected = " ".join(task["expected"].split())
        compact = " ".join(code.split())
        records.append(
            {
                "task_id": task["task_id"],
                "category": task["category"],
                "level": task["level"],
                "mode": task["mode"],
                "prompt_tokens": len(prompt_ids),
                "eos_probability": round(eos_probability, 6),
                "first_token_is_eos": first_is_eos,
                "immediate_eos": immediate_eos,
                "completion_tokens": len(new_ids),
                "non_empty": bool(completion.strip()),
                "substantive": len("".join(completion.split())) >= 20,
                "syntax_valid": _syntax_ok(syntax_source),
                "expected_contained": bool(expected) and expected in compact,
                "first_line_match": bool(code.strip())
                and " ".join(code.splitlines()[0].split()) == expected,
                "exact": bool(expected) and compact == expected,
                "completion": completion,
                **repetition_stats(completion),
            }
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    by_category: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_category.setdefault(record["category"], []).append(record)
    category_metrics = {
        category: {
            "tasks": len(items),
            "non_empty": _rate([item["non_empty"] for item in items]),
            "syntax": _rate([item["syntax_valid"] for item in items]),
            "expected_contained": _rate([item["expected_contained"] for item in items]),
            "immediate_eos": _rate([item["immediate_eos"] for item in items]),
        }
        for category, items in sorted(by_category.items())
    }
    return {
        "label": label,
        "path": str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path),
        "sha256": _sha256(path),
        "add_bos": add_bos,
        "repetition_penalty": repetition_penalty,
        "tasks": len(records),
        "non_empty": _rate([record["non_empty"] for record in records]),
        "substantive": _rate([record["substantive"] for record in records]),
        "syntax": _rate([record["syntax_valid"] for record in records]),
        "expected_contained": _rate([record["expected_contained"] for record in records]),
        "first_line_match": _rate([record["first_line_match"] for record in records]),
        "exact": _rate([record["exact"] for record in records]),
        "immediate_eos": _rate([record["immediate_eos"] for record in records]),
        "first_token_eos": _rate([record["first_token_is_eos"] for record in records]),
        "mean_eos_probability": round(
            sum(record["eos_probability"] for record in records) / len(records), 6
        ),
        "mean_completion_tokens": round(
            sum(record["completion_tokens"] for record in records) / len(records), 2
        ),
        "repetition": _rate([record["repeated_line_rate"] == 0 for record in records]),
        "mean_repeated_line_rate": round(
            sum(record["repeated_line_rate"] for record in records if record["repeated_line_rate"] is not None)
            / max(sum(1 for record in records if record["repeated_line_rate"] is not None), 1),
            4,
        ),
        "functional_pass_rate": None,
        "functional_unavailable_reason": "no_isolated_sandbox; generated code is not executed",
        "categories": category_metrics,
        "duration_seconds": round(time.perf_counter() - started, 2),
        "records": records,
    }


def _label(path: Path) -> str:
    return f"{path.parent.name}/{path.stem}"


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--tasks", type=Path, default=TASKS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--add-bos", action="store_true")
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    doc = json.loads(args.tasks.read_text(encoding="utf-8"))
    tasks = doc["tasks"]
    if len(tasks) < 30:
        raise ValueError("Task set must contain at least 30 tasks")
    if "benchmark" in doc.get("suite", "") and len(doc["categories"]) != 17:
        raise ValueError("Benchmark must contain 17 categories")

    results = [
        evaluate_checkpoint(
            _label(Path(spec)),
            Path(spec),
            tasks,
            tokenizer,
            add_bos=args.add_bos,
            repetition_penalty=args.repetition_penalty,
            device=device,
        )
        for spec in args.checkpoint
    ]
    reference = None
    if args.reference:
        reference = evaluate_checkpoint(
            _label(Path(args.reference)),
            Path(args.reference),
            tasks,
            tokenizer,
            add_bos=args.add_bos,
            repetition_penalty=args.repetition_penalty,
            device=device,
        )

    report = {
        "suite": doc["suite"],
        "task_count": len(tasks),
        "categories": doc["categories"],
        "decoding": {
            "add_bos": args.add_bos,
            "repetition_penalty": args.repetition_penalty,
            "temperature": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
        "checkpoints": results,
        "reference": reference,
    }
    if reference is not None:
        for entry in results:
            report.setdefault("comparisons", []).append(
                {
                    "label": entry["label"],
                    "reference_label": reference["label"],
                    "syntax_delta": _delta(entry["syntax"], reference["syntax"]),
                    "contained_delta": _delta(entry["expected_contained"], reference["expected_contained"]),
                    "non_empty_delta": _delta(entry["non_empty"], reference["non_empty"]),
                    "immediate_eos_delta": _delta(entry["immediate_eos"], reference["immediate_eos"]),
                }
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for entry in results:
        print(
            json.dumps(
                {
                    "event": "python_benchmark",
                    "label": entry["label"],
                    "non_empty": entry["non_empty"]["rate"],
                    "syntax": entry["syntax"]["rate"],
                    "contained": entry["expected_contained"]["rate"],
                    "immediate_eos": entry["immediate_eos"]["rate"],
                    "mean_tokens": entry["mean_completion_tokens"],
                    "functional": entry["functional_pass_rate"],
                }
            ),
            flush=True,
        )
    print(json.dumps({"event": "done", "output": str(args.output)}), flush=True)
    return 0


def _delta(value: dict[str, Any], baseline: dict[str, Any]) -> float | None:
    if value["rate"] is None or baseline["rate"] is None:
        return None
    return round(value["rate"] - baseline["rate"], 4)


if __name__ == "__main__":
    raise SystemExit(main())
