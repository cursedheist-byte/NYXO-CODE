"""Measure the first-step token distribution of 8K checkpoints on both suites.

Answers a single question with numbers: does instruction tuning raise the
probability that the model emits <eos> (empty response) immediately after a
raw code prefix? No code is executed; this is inference only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from src.model import DecoderOnlyTransformer, ModelConfig, load_checkpoint  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER_8K = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
TOKENIZER_512 = ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1"
SUITES = {
    "instruction": ROOT / "docs/evaluation/phase7-cycle2-v1_cycle2_best_step1708.json",
    "regression": ROOT / "docs/evaluation/phase7-cycle2-v1_cycle2_best_step1708.json",
}
CHECKPOINTS = {
    "baseline_512_step4905": (
        TOKENIZER_512,
        ROOT / "studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt",
    ),
    "cycle1_ft_step1124": (
        TOKENIZER_512,
        ROOT / "studio/workspace/runs/phase7-cycle1-instruct-d949013b0b39/checkpoint_best_step_00001124.pt",
    ),
    "pretrain_8k_step4905": (
        TOKENIZER_8K,
        ROOT / "studio/workspace/runs/phase7-cycle2-8k-ba170e7334af/checkpoint_final.pt",
    ),
    "cycle3_pretrain_8k_step9810": (
        TOKENIZER_8K,
        ROOT / "studio/workspace/runs/phase7-cycle3-8k-f169f5781ea5/checkpoint_final.pt",
    ),
    "cycle2_ft_step1708": (
        TOKENIZER_8K,
        ROOT / "studio/workspace/runs/phase7-cycle2-instruct-5b7ff4bc45c0/checkpoint_best_step_00001708.pt",
    ),
}
OUT = ROOT / "docs/evaluation/phase7_first_token_diagnostic.json"


def _load_tasks(suite: str) -> list[dict]:
    payload = json.loads(SUITES[suite].read_text(encoding="utf-8"))
    return payload[suite]["records"]


@torch.no_grad()
def _probe(model, tokenizer, prompt: str, *, add_bos: bool, context: int) -> dict:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if add_bos:
        ids = [tokenizer.special_token_id("<bos>"), *ids]
    ids = ids[: context - 64]
    input_ids = torch.tensor([ids], dtype=torch.long)
    logits = model(input_ids).logits[0, -1]
    eos_id = tokenizer.special_token_id("<eos>")

    # Reproduce generation.py's repetition penalty exactly: it is applied to the
    # last 64 positions of the *prompt*, including prompt tokens, not only to
    # newly generated tokens.
    penalized = logits.clone()
    recent = set(ids[-64:])
    for token_id in recent:
        if penalized[token_id] > 0:
            penalized[token_id] /= 1.1
        else:
            penalized[token_id] *= 1.1

    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(logits, 5)
    top_ids = [int(i) for i in top.indices]
    pen_top = torch.topk(penalized, 5)
    pen_top_ids = [int(i) for i in pen_top.indices]
    return {
        "prompt_tokens": len(ids),
        "eos_probability": round(float(probs[eos_id].item()), 6),
        "eos_rank": int((logits > logits[eos_id]).sum().item()) + 1,
        "top1_token": tokenizer.id_to_token(top_ids[0]),
        "top1_is_eos": top_ids[0] == eos_id,
        "top5": [tokenizer.id_to_token(i) for i in top_ids],
        "top5_probs": [round(float(probs[i].item()), 4) for i in top_ids],
        "penalized_top1_token": tokenizer.id_to_token(pen_top_ids[0]),
        "penalized_top1_is_eos": pen_top_ids[0] == eos_id,
        "penalty_flipped_argmax": pen_top_ids[0] != top_ids[0],
        "prompt_tokens_penalized": len(recent & set(range(len(logits)))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    results: dict = {"schema_version": 2, "checkpoints": {}}
    for label, (tokenizer_dir, path) in CHECKPOINTS.items():
        tokenizer = NyxoTokenizer.from_pretrained(tokenizer_dir)
        metadata = torch.load(path, map_location="cpu", weights_only=False)["metadata"]
        config = ModelConfig.from_dict(metadata["model_config"])
        model = DecoderOnlyTransformer(config)
        load_checkpoint(path, model, tokenizer, map_location="cpu")
        model.eval()
        entry = {
            "path": str(path.relative_to(ROOT)),
            "tokenizer": tokenizer.config.version,
            "vocab_size": config.vocab_size,
            "parameters": sum(p.numel() for p in model.parameters()),
            "step": metadata.get("training_step"),
            "suites": {},
        }
        for suite in ("instruction", "regression"):
            tasks = _load_tasks(suite)
            if args.limit:
                tasks = tasks[: args.limit]
            rows = []
            for task in tasks:
                probe = _probe(model, tokenizer, task["prompt"], add_bos=True, context=config.max_sequence_length)
                rows.append(
                    {
                        "task_id": task["task_id"],
                        "kind": task["kind"],
                        "language": task["language"],
                        **probe,
                    }
                )
            n = len(rows)
            entry["suites"][suite] = {
                "tasks": n,
                "immediate_eos_rate": round(sum(r["top1_is_eos"] for r in rows) / n, 6),
                "mean_eos_probability": round(sum(r["eos_probability"] for r in rows) / n, 6),
                "mean_eos_rank": round(sum(r["eos_rank"] for r in rows) / n, 3),
                "penalized_immediate_eos_rate": round(
                    sum(r["penalized_top1_is_eos"] for r in rows) / n, 6
                ),
                "penalty_flip_rate": round(sum(r["penalty_flipped_argmax"] for r in rows) / n, 6),
                "by_language": {},
                "records": rows,
            }
            for language in sorted({r["language"] for r in rows}):
                subset = [r for r in rows if r["language"] == language]
                entry["suites"][suite]["by_language"][language] = {
                    "tasks": len(subset),
                    "immediate_eos_rate": round(sum(r["top1_is_eos"] for r in subset) / len(subset), 6),
                    "mean_eos_probability": round(sum(r["eos_probability"] for r in subset) / len(subset), 6),
                    "penalized_immediate_eos_rate": round(
                        sum(r["penalized_top1_is_eos"] for r in subset) / len(subset), 6
                    ),
                }
        results["checkpoints"][label] = entry
        print(f"{label}: " + " | ".join(
            f"{suite} eos@1={v['immediate_eos_rate']:.3f} penalized={v['penalized_immediate_eos_rate']:.3f} "
            f"p_eos={v['mean_eos_probability']:.3f} flip={v['penalty_flip_rate']:.3f}"
            for suite, v in entry["suites"].items()
        ), flush=True)

    results["generated_at_unix"] = int(time.time())
    results["note"] = "Inference only. No generated code executed. Greedy first-step argmax equals the empty-output decision."
    OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
