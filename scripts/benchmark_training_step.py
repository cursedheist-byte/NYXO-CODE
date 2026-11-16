"""Measure synthetic forward/backward cost for preflight planning only.

Uses random token ids, the project Transformer, and no dataset. By default no
optimizer step is applied and no checkpoint is written; this is a memory and
step-time benchmark, not training.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model/phase5a_5m.json")
    parser.add_argument("--vocab-size", type=int, default=512)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--apply-step", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    config = ModelConfig.load(args.model_config).resolve(args.vocab_size, 0)
    if args.sequence_length > config.max_sequence_length:
        raise ValueError("sequence length exceeds model context")
    torch.manual_seed(5050)
    model = DecoderOnlyTransformer(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01) if args.apply_step else None

    results = []
    for batch_size in args.batch_sizes:
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        tokens = torch.randint(0, args.vocab_size, (batch_size, args.sequence_length), device=device)
        target = torch.randint(1, args.vocab_size, (batch_size, args.sequence_length), device=device)
        times = []
        for iteration in range(args.warmup + args.iterations):
            _sync(device)
            started = time.perf_counter()
            output = model(tokens, targets=target)
            loss = output.loss
            loss.backward()
            if optimizer is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            _sync(device)
            if iteration >= args.warmup:
                times.append(time.perf_counter() - started)
        mean_step = sum(times) / len(times)
        results.append(
            {
                "batch_size": batch_size,
                "sequence_length": args.sequence_length,
                "tokens_per_step": batch_size * args.sequence_length,
                "mean_step_seconds": round(mean_step, 6),
                "tokens_per_second": round(batch_size * args.sequence_length / mean_step, 1),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
            }
        )
        del tokens, target, output, loss

    print(
        json.dumps(
            {
                "measurement_type": "synthetic_benchmark",
                "optimizer_step_applied": args.apply_step,
                "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                "vocab_size": args.vocab_size,
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
