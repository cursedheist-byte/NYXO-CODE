"""Evaluate Cycle 4 pretraining checkpoints against the frozen regression gate.

Uses the published 25-task regression suite (saved as a frozen prompt file) and
three fixed decoding presets. It measures non-empty output and immediate EOS,
not only loss. No generated code is executed; syntax checks parse only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import evaluate_cycle1 as E  # noqa: E402
from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.model.generation import generate_ids  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
TASKS_PATH = ROOT / "docs/evaluation/phase7_regression_probe_prompts.json"
OUTPUT = ROOT / "docs/evaluation/phase7_cycle4_pretrain_gates.json"
CONTEXT = 256
MAX_NEW_TOKENS = 96

PRESETS = {
    "no_bos": {"add_bos": False, "repetition_penalty": 1.0},
    "bos": {"add_bos": True, "repetition_penalty": 1.0},
    "bos_penalty_1_1": {"add_bos": True, "repetition_penalty": 1.1},
}


def _rate(values: list[bool]) -> dict[str, Any]:
    passed = sum(1 for value in values if value)
    return {
        "passed": passed,
        "checked": len(values),
        "rate": round(passed / len(values), 4) if values else None,
    }


@torch.no_grad()
def evaluate_preset(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    tasks: list[dict[str, Any]],
    preset: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    bos_id = tokenizer.special_token_id("<bos>")
    eos_id = tokenizer.special_token_id("<eos>")
    model.eval()
    records = []
    for task in tasks:
        prompt_ids = tokenizer.encode(task["prompt"], add_special_tokens=False)
        if preset["add_bos"]:
            prompt_ids = [bos_id, *prompt_ids]
        if len(prompt_ids) > CONTEXT - 8:
            prompt_ids = prompt_ids[-(CONTEXT - 8) :]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        logits = model(input_ids).logits[0, -1]
        eos_probability = float(F.softmax(logits, dim=-1)[eos_id].item())
        first_token_is_eos = int(torch.argmax(logits).item()) == eos_id
        budget = min(MAX_NEW_TOKENS, CONTEXT - len(prompt_ids))
        if budget < 4:
            raise ValueError(f"{task['task_id']} leaves only {budget} generation tokens")
        generated = generate_ids(
            model,
            input_ids,
            max_new_tokens=budget,
            eos_token_id=eos_id,
            temperature=0.0,
            repetition_penalty=preset["repetition_penalty"],
        )
        new_ids = generated[0, len(prompt_ids) :].tolist()
        immediate_eos = bool(new_ids) and new_ids[0] == eos_id
        if eos_id in new_ids:
            new_ids = new_ids[: new_ids.index(eos_id)]
        completion = tokenizer.decode(new_ids)
        score = E.score(
            task["kind"],
            completion,
            task["expected"],
            task["language"],
            task.get("syntax_mode"),
            "regression",
        )
        records.append(
            {
                "task_id": task["task_id"],
                "kind": task["kind"],
                "language": task["language"],
                "prompt_tokens": len(prompt_ids),
                "eos_probability": round(eos_probability, 6),
                "first_token_is_eos": first_token_is_eos,
                "immediate_eos": immediate_eos,
                "completion_tokens": len(new_ids),
                "non_empty": bool(completion.strip()),
                "completion": completion,
                **score,
            }
        )
    return {
        "preset": preset,
        "tasks": len(records),
        "non_empty": _rate([record["non_empty"] for record in records]),
        "immediate_eos": _rate([record["immediate_eos"] for record in records]),
        "first_token_eos": _rate([record["first_token_is_eos"] for record in records]),
        "mean_eos_probability": round(
            sum(record["eos_probability"] for record in records) / len(records), 6
        ) if records else None,
        "mean_completion_tokens": round(
            sum(record["completion_tokens"] for record in records) / len(records), 2
        ) if records else None,
        "syntax": _rate([record["syntax_valid"] for record in records if record["syntax_valid"] is not None]),
        "contract_followed": _rate([record["contract_followed"] for record in records]),
        "delimiter_balance": _rate([record["delimiter_balance"] for record in records]),
        "records": records,
    }


def _gate(result: dict[str, Any]) -> dict[str, Any]:
    non_empty = result["non_empty"]["rate"]
    immediate = result["immediate_eos"]["rate"]
    return {
        "non_empty_ge_90": non_empty is not None and non_empty >= 0.90,
        "immediate_eos_le_5": immediate is not None and immediate <= 0.05,
        "passed": non_empty is not None and non_empty >= 0.90 and immediate is not None and immediate <= 0.05,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--tasks", type=Path, default=TASKS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    task_doc = json.loads(args.tasks.read_text(encoding="utf-8"))
    tasks = task_doc["tasks"]
    if len(tasks) != 25:
        raise ValueError(f"Expected the frozen 25-task suite, found {len(tasks)}")

    def evaluate_checkpoint(label: str, spec: str) -> dict[str, Any]:
        path = Path(spec)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(payload["metadata"]["model_config"])
        model = DecoderOnlyTransformer(config)
        load_checkpoint(path, model, tokenizer)
        model.to(device)
        started = time.perf_counter()
        presets = {
            name: evaluate_preset(model, tokenizer, tasks, preset, device)
            for name, preset in PRESETS.items()
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gates = {name: _gate(result) for name, result in presets.items()}
        return {
            "label": label,
            "path": str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path),
            "sha256": E.sha256_file(path),
            "parameter_count": payload["metadata"].get("model_parameter_count"),
            "presets": {name: {key: value for key, value in result.items() if key != "records"} for name, result in presets.items()},
            "gates": gates,
            "best_non_empty": max(
                (result["non_empty"]["rate"] or 0.0) for result in presets.values()
            ),
            "best_immediate_eos": min(
                (result["immediate_eos"]["rate"] if result["immediate_eos"]["rate"] is not None else 1.0)
                for result in presets.values()
            ),
            "duration_seconds": round(time.perf_counter() - started, 2),
            "records": {name: presets[name]["records"] for name in presets},
        }

    results = [evaluate_checkpoint(Path(spec).stem, spec) for spec in args.checkpoint]
    reference = None
    if args.reference:
        reference = evaluate_checkpoint(Path(args.reference).stem, args.reference)
    report = {
        "suite": str(args.tasks.relative_to(ROOT)).replace("\\", "/"),
        "task_count": len(tasks),
        "presets": {name: preset for name, preset in PRESETS.items()},
        "required_presets": ["no_bos", "bos"],
        "checkpoints": results,
        "reference": reference,
    }
    for entry in results:
        entry["required_gate_passed"] = all(
            entry["gates"][name]["passed"] for name in report["required_presets"]
        )
    if reference is not None:
        for entry in results:
            best_no_bos = entry["presets"]["no_bos"]
            reference_no_bos = reference["presets"]["no_bos"]
            entry["continuation_regression"] = {
                "reference_label": reference["label"],
                "reference_best_non_empty": reference["best_non_empty"],
                "delta": round(entry["best_non_empty"] - reference["best_non_empty"], 4),
                "no_major_regression": entry["best_non_empty"] >= reference["best_non_empty"] - 0.05,
                "no_bos_mean_tokens_delta": round(
                    (best_no_bos["mean_completion_tokens"] or 0.0)
                    - (reference_no_bos["mean_completion_tokens"] or 0.0),
                    2,
                ),
                "no_bos_first_token_eos_delta": round(
                    (best_no_bos["first_token_eos"]["rate"] or 0.0)
                    - (reference_no_bos["first_token_eos"]["rate"] or 0.0),
                    4,
                ),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for entry in results:
        best = max(entry["presets"], key=lambda name: entry["presets"][name]["non_empty"]["rate"] or 0.0)
        preset = entry["presets"][best]
        print(
            json.dumps(
                {
                    "event": "gate_result",
                    "label": entry["label"],
                    "best_preset": best,
                    "non_empty": preset["non_empty"]["rate"],
                    "immediate_eos": preset["immediate_eos"]["rate"],
                    "first_token_eos": preset["first_token_eos"]["rate"],
                    "mean_tokens": preset["mean_completion_tokens"],
                    "gates": entry["gates"],
                    "required_gate_passed": entry["required_gate_passed"],
                }
            ),
            flush=True,
        )
    print(json.dumps({"event": "done", "output": str(args.output)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
