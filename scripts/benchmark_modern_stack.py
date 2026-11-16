"""Benchmark the modern training stack on the available GPU.

The point of this script is to turn the architecture proposal into measured
numbers: how many tokens per second each candidate configuration reaches,
how much VRAM it reserves, and whether the optimizer step fits in the
12 GB card. It is the evidence behind the scaling table in
``docs/ARCHITECTURE_REDESIGN.md``.

Run with::

    .venv/Scripts/python.exe scripts/benchmark_modern_stack.py
    .venv/Scripts/python.exe scripts/benchmark_modern_stack.py --full
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig, swiglu_hidden_dim  # noqa: E402
from src.training.modern.trainer import TrainingConfig  # noqa: E402

VOCAB = 8192


def candidate_configs() -> list[dict]:
    """Candidate model shapes, from the current baseline up to the local ceiling."""

    return [
        {
            "name": "29m-baseline-equivalent",
            "num_layers": 8,
            "num_heads": 8,
            "num_kv_heads": 8,
            "embedding_dim": 512,
            "max_sequence_length": 1024,
        },
        {
            "name": "64m",
            "num_layers": 10,
            "num_heads": 10,
            "num_kv_heads": 2,
            "embedding_dim": 640,
            "max_sequence_length": 1024,
        },
        {
            "name": "132m-gqa",
            "num_layers": 20,
            "num_heads": 12,
            "num_kv_heads": 4,
            "embedding_dim": 768,
            "max_sequence_length": 1024,
        },
        {
            "name": "132m-mha",
            "num_layers": 20,
            "num_heads": 12,
            "num_kv_heads": 12,
            "embedding_dim": 768,
            "max_sequence_length": 1024,
        },
        {
            "name": "273m-gqa",
            "num_layers": 24,
            "num_heads": 16,
            "num_kv_heads": 4,
            "embedding_dim": 1024,
            "max_sequence_length": 1024,
        },
        {
            "name": "273m-gqa-ctx2048",
            "num_layers": 24,
            "num_heads": 16,
            "num_kv_heads": 4,
            "embedding_dim": 1024,
            "max_sequence_length": 2048,
        },
    ]


def benchmark(spec: dict, device: torch.device, max_tokens: int, steps: int, warmup: int) -> dict:
    config = ModernModelConfig(
        num_layers=spec["num_layers"],
        num_heads=spec["num_heads"],
        num_kv_heads=spec["num_kv_heads"],
        embedding_dim=spec["embedding_dim"],
        ffn_hidden_dim=swiglu_hidden_dim(spec["embedding_dim"]),
        max_sequence_length=spec["max_sequence_length"],
        vocab_size=VOCAB,
        dropout=0.0,
        seed=1337,
    )
    model = ModernDecoderOnlyTransformer(config, use_checkpoint=True).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=(device.type == "cuda")
    )

    sequence_length = min(1024, config.max_sequence_length)
    tokens_per_batch = max_tokens
    records = max(1, tokens_per_batch // sequence_length)

    input_ids = torch.randint(0, VOCAB, (records, sequence_length), device=device)
    targets = input_ids.clone()
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)

    def step() -> float:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(input_ids, targets=targets, attention_mask=attention_mask)
        assert output.loss is not None
        output.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return float(output.loss.detach())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    try:
        for _ in range(warmup):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(steps):
            step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
    except torch.cuda.OutOfMemoryError as error:
        return {
            "name": spec["name"],
            "status": "OOM",
            "parameters": model.parameter_count(),
            "error": str(error)[:200],
        }

    tokens = records * sequence_length * steps
    result = {
        "name": spec["name"],
        "status": "ok",
        "parameters": model.parameter_count(),
        "layers": config.num_layers,
        "heads": config.num_heads,
        "kv_heads": config.num_kv_heads,
        "embedding_dim": config.embedding_dim,
        "ffn_hidden_dim": config.ffn_hidden_dim,
        "context": config.max_sequence_length,
        "records_per_batch": records,
        "tokens_per_batch": records * sequence_length,
        "tokens_per_second": round(tokens / elapsed, 1),
        "seconds_per_step": round(elapsed / steps, 4),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1) if device.type == "cuda" else 0,
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 1024**2, 1) if device.type == "cuda" else 0,
    }
    del model, optimizer, input_ids, targets, attention_mask
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-tokens", type=int, default=16384, help="tokens per optimiser micro-step")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--full", action="store_true", help="include the larger candidates")
    parser.add_argument("--output", type=str, default="docs/evaluation/modern_stack_benchmark.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = candidate_configs()
    if not args.full:
        specs = [s for s in specs if s["name"] in {"29m-baseline-equivalent", "64m", "132m-gqa"}]

    results = []
    for spec in specs:
        print(f"running {spec['name']} ...", flush=True)
        result = benchmark(spec, device, args.max_tokens, args.steps, args.warmup)
        results.append(result)
        print(json.dumps(result, indent=2), flush=True)

    payload = {
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "precision": "bf16 autocast",
        "gradient_checkpointing": True,
        "optimizer": "AdamW (fp32 states, fused)",
        "max_tokens_per_micro_step": args.max_tokens,
        "results": results,
    }
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"written {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
