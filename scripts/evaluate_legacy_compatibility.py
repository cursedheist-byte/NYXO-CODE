"""Re-run the historical core_v1 and phase5b fixtures for direct comparison.

This uses the same fixture files, tokenizer, greedy decoding and scoring rules
as the recorded baselines. Generated code is parsed, never executed.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.runner import EvaluationTask, run_evaluation  # noqa: E402
from src.model import (  # noqa: E402
    DecoderOnlyTransformer,
    ModelConfig,
    generate_text,
    load_checkpoint,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER_DIR = ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1"
OUT_DIR = ROOT / "docs/evaluation"
CORE_FIXTURES = ROOT / "studio/eval/fixtures/core_v1.jsonl"
PHASE5B_FIXTURES = ROOT / "configs/evaluation/phase5b_synthetic_tasks.jsonl"
CHECKPOINTS = (
    ("v2_4905", ROOT / "studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt"),
    ("5m_420", ROOT / "studio/workspace/runs/6311954802584e1786a65e4486b2682c/checkpoint_step_00000420_r1.pt"),
    ("5m_smoke", ROOT / "runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt"),
    ("495k", ROOT / "checkpoints/phase3_reference_model.pt"),
)
SYNTAX_CATEGORIES = {
    "code_completion",
    "function_generation",
    "debugging",
    "refactoring",
    "syntax_correctness",
}


def normalise(text: str) -> str:
    return " ".join(text.split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(path: Path, tokenizer: NyxoTokenizer, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata") or {}
    config = ModelConfig.from_dict(metadata["model_config"])
    model = DecoderOnlyTransformer(config)
    load_checkpoint(path, model, tokenizer)
    model.to(device).eval()
    return model, metadata


def core_fixtures() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in CORE_FIXTURES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_core(fixture: dict[str, Any], generated: str) -> dict[str, Any]:
    prompt = str(fixture["prompt"])
    expected = str(fixture.get("expected") or "")
    completion = generated[len(prompt) :] if generated.startswith(prompt) else generated
    language = fixture.get("language")
    category = fixture.get("category")
    exact = bool(expected) and normalise(completion) == normalise(expected)
    prefix = bool(expected) and normalise(expected).startswith(normalise(completion))
    syntax_source = (prompt + completion) if category in SYNTAX_CATEGORIES else completion
    syntax = None
    if language == "python":
        try:
            ast.parse(syntax_source)
            syntax = True
        except SyntaxError:
            syntax = False
    return {
        "completion": completion,
        "expected": expected,
        "exact_match": exact,
        "prefix_match": prefix,
        "syntax_valid": syntax,
        "non_empty": bool(completion.strip()),
    }


def fixture_loss(model, tokenizer, prompt: str, expected: str, device) -> float | None:
    ids = tokenizer.encode(prompt + "\n" + expected, add_special_tokens=True)
    if not (2 <= len(ids) <= model.config.max_sequence_length):
        return None
    input_ids = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([ids[1:]], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model(input_ids, targets=targets)
    assert output.loss is not None
    return float(output.loss.item())


def run_core(model, tokenizer, device) -> dict[str, Any]:
    fixtures = core_fixtures()
    results = []
    for fixture in fixtures:
        generated = generate_text(
            model,
            tokenizer,
            fixture["prompt"],
            max_new_tokens=16,
            temperature=0.0,
        )
        scored = score_core(fixture, generated)
        scored["loss"] = fixture_loss(
            model, tokenizer, fixture["prompt"], fixture.get("expected") or "", device
        )
        scored.update(
            {
                "id": fixture["id"],
                "category": fixture.get("category"),
                "language": fixture.get("language"),
                "prompt": fixture["prompt"],
                "generated_output": generated,
            }
        )
        results.append(scored)
    losses = [item["loss"] for item in results if item["loss"] is not None]
    syntax_values = [item["syntax_valid"] for item in results if item["syntax_valid"] is not None]
    return {
        "fixtures": len(results),
        "fixtures_with_loss": len(losses),
        "mean_fixture_loss": round(sum(losses) / len(losses), 6) if losses else None,
        "perplexity": round(math.exp(sum(losses) / len(losses)), 4) if losses else None,
        "exact_match_rate": round(sum(item["exact_match"] for item in results) / len(results), 4),
        "prefix_match_rate": round(sum(item["prefix_match"] for item in results) / len(results), 4),
        "syntax_rate": round(sum(1 for value in syntax_values if value) / len(syntax_values), 4)
        if syntax_values
        else None,
        "results": results,
    }


def run_phase5b(model, tokenizer, checkpoint: Path) -> dict[str, Any]:
    tasks = [
        EvaluationTask.from_dict(json.loads(line))
        for line in PHASE5B_FIXTURES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    evaluation = run_evaluation(
        model,
        tokenizer,
        tasks,
        checkpoint_path=checkpoint,
        decoding={"max_new_tokens": 16, "temperature": 0.0, "top_k": None},
    )
    return evaluation.to_dict()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core_results = {}
    phase5b_results = {}
    for label, path in CHECKPOINTS:
        print(f"=== legacy fixtures: {label} ===")
        model, metadata = load_model(path, tokenizer, device)
        core = run_core(model, tokenizer, device)
        core_results[label] = {
            "checkpoint_path": str(path),
            "checkpoint_sha256": sha256_file(path),
            "parameter_count": model.parameter_count(),
            "model_config": model.config.to_dict(),
            **core,
        }
        phase5b_results[label] = run_phase5b(model, tokenizer, path)
        print(
            f"core_v1 loss {core['mean_fixture_loss']} exact {core['exact_match_rate']} "
            f"prefix {core['prefix_match_rate']} syntax {core['syntax_rate']} | "
            f"phase5b passed {phase5b_results[label]['summary']['passed_count']}/"
            f"{phase5b_results[label]['summary']['task_count']}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (OUT_DIR / "legacy_core_v1_recheck.json").write_text(
        json.dumps(
            {
                "fixture_file": str(CORE_FIXTURES),
                "decoding": {"max_new_tokens": 16, "temperature": 0.0},
                "comparison_baseline": "docs/EVALUATION_BASELINE_REPORT.md",
                "checkpoints": core_results,
                "execution": {"executed": False, "note": "Generated code was parsed, not executed."},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (OUT_DIR / "phase5b_fixture_recheck.json").write_text(
        json.dumps(
            {
                "fixture_file": str(PHASE5B_FIXTURES),
                "comparison_baseline": "configs/evaluation/phase5b_baseline_results.json",
                "checkpoints": phase5b_results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("wrote legacy comparison artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
