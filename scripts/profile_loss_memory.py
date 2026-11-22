"""Measure the memory and throughput cost of the chunked vocabulary loss.

With a 32k vocabulary the logit tensor is the largest allocation in the
training step: a batch of 32 x 1024 supervised tokens needs 2.1 GB in
bf16 and a further 4.3 GB for the float32 copy that ``cross_entropy``
wants. This script measures what the chunked projection actually costs on
the real GPU, for several chunk sizes and batch shapes, so the launch
configuration is chosen from measurements rather than from theory.

The interesting question is whether chunking lowers the **peak** memory or
only the transient one: ``cross_entropy`` retains its float32 log-softmax
output for the backward pass, so a naive chunk loop keeps one retained
copy per chunk and the peak is unchanged. The script therefore also
measures a *recomputed* chunk loop, where the logits are rebuilt during
the backward pass and only the hidden states are kept.

Usage::

    .venv/Scripts/python.exe scripts/profile_loss_memory.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig  # noqa: E402


def measure(
    model: ModernDecoderOnlyTransformer,
    batch_size: int,
    seq_len: int,
    supervised_fraction: float,
    device: torch.device,
    repeats: int = 3,
) -> dict:
    """Run a full training step and report peak memory and throughput."""

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model.train()

    generator = torch.Generator(device="cpu").manual_seed(1234)
    input_ids = torch.randint(
        0, model.vocab_size, (batch_size, seq_len), generator=generator, dtype=torch.long
    ).to(device)
    # Next-token targets: position t predicts the token at t+1. Using the
    # input tokens as their own targets makes the copy task trivial (the LM
    # head is tied to the embedding), which flatters the measured loss and
    # hides a real training-signal bug.
    targets = torch.full_like(input_ids, -100)
    targets[:, :-1] = input_ids[:, 1:]
    prompt_tokens = int(seq_len * (1.0 - supervised_fraction))
    if prompt_tokens:
        # The masked span covers the *predicted* tokens, so the boundary is
        # one position earlier than the span of the prompt itself.
        targets[:, : max(0, prompt_tokens - 1)] = -100

    def step() -> torch.Tensor:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(input_ids, targets=targets)
        output.loss.backward()
        model.zero_grad(set_to_none=True)
        return output.loss

    # Warm-up (also allocates the optimiser state lazily on the first step).
    for _ in range(2):
        loss = step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)

    started = time.perf_counter()
    for _ in range(repeats):
        loss = step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    supervised = batch_size * seq_len - batch_size * prompt_tokens
    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "supervised_tokens": supervised,
        "seconds_per_step": round(elapsed / repeats, 4),
        "tokens_per_second": round(supervised * repeats / elapsed, 1),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device) / 1024**2, 1),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 1024**2, 1),
        "loss": round(float(loss.detach()), 6),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/model/modern_132m_ctx1024.json")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--supervised-fraction", type=float, default=1.0)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["0:recompute", "4096:norecompute", "4096:recompute", "1024:recompute"],
        help="each variant is <loss_chunk_tokens>:<recompute|norecompute>; "
        "loss_chunk_tokens=0 disables chunking",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = ModernModelConfig.load(args.config).resolve(args.vocab_size)

    results = []
    for variant in args.variants:
        chunk_text, _, recompute_text = variant.partition(":")
        chunk = int(chunk_text)
        recompute = recompute_text.strip() != "norecompute"
        config = ModernModelConfig.from_dict(base.to_dict())
        # Bypass the constructor validation so that 0 ("no chunking") can be
        # measured as the baseline.
        object.__setattr__(config, "loss_chunk_tokens", chunk)
        object.__setattr__(config, "loss_chunk_recompute", recompute)
        model = ModernDecoderOnlyTransformer(config, use_checkpoint=True).to(device)
        stats = measure(
            model, args.batch_size, args.seq_len, args.supervised_fraction, device,
            repeats=args.repeats,
        )
        stats["loss_chunk_tokens"] = chunk
        stats["loss_chunk_recompute"] = recompute
        stats["variant"] = variant
        stats["parameters"] = model.parameter_count()
        results.append(stats)
        print(json.dumps(stats), flush=True)
        del model
        torch.cuda.empty_cache()

    payload = {
        "config": str(args.config),
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_vram_mb": (
            torch.cuda.get_device_properties(0).total_memory / 1024**2 if device.type == "cuda" else 0
        ),
        "results": results,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"written {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
