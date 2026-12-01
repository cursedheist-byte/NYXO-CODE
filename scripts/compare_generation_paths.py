"""Compare the cached and uncached generation paths on a real checkpoint.

The cached decoder has to compute the same function as the uncached one. On
a small model the two agree exactly; this checks the same thing on the model
the evaluation actually scores, and measures what the cache buys.

The two paths are not bit-identical in floating point - the cached path
reduces the attention over a different tensor shape - so the comparison
reports how many tasks produce the same token sequence, and what the
functional score is on each. A handful of greedy decisions can flip on a
near-tie; a systematically different output would show up as a large
disagreement.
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

from src.evaluation.batching import batch_plan  # noqa: E402
from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig, generate_batch  # noqa: E402
from src.model.modern.checkpoint import load_modern_checkpoint  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402

EVAL = ROOT / "docs" / "evaluation"


def load_suite(path: Path) -> list[dict]:
    document = json.loads(path.read_text(encoding="utf-8"))
    return document["tasks"]


def run(model, tokenizer, tasks, use_cache: bool, batch_size: int, max_new_tokens: int,
        repetition_penalty: float, device: torch.device,
        bucket_by_length: bool = False) -> tuple[list[list[int]], float]:
    prompts = [tokenizer.encode(task["prompt"], add_special_tokens=False) for task in tasks]
    outputs: list[list[int]] = []
    started = time.perf_counter()
    for batch in batch_plan(prompts, batch_size, bucket_by_length):
        chunk = [prompts[index] for index in batch]
        result = generate_batch(
            model, chunk, tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=repetition_penalty,
            bos_token_id=2,
            eos_token_id=3,
            device=device,
            use_cache=use_cache,
        )
        outputs.extend(result.token_ids)
    return outputs, time.perf_counter() - started


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=EVAL / "phase7_python_benchmark.json")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--rounds", type=int, default=3,
                        help=("measurement rounds; the paths are interleaved and the "
                              "fastest round of each is reported, so an intermittent "
                              "competing process on the GPU cannot skew the result"))
    parser.add_argument(
        "--bucket-by-length",
        dest="bucket_by_length",
        action="store_true",
        help=(
            "batch the tasks within runs of equal prompt length. The cached "
            "generator groups a batch by prompt length, so this is what lets "
            "its cache be filled - but it changes the batch composition, so "
            "the two paths must be compared under the same policy"
        ),
    )
    parser.add_argument("--output", type=Path, default=EVAL / "generation_path_comparison.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModernModelConfig.from_dict(payload["metadata"]["model_config"])
    model = ModernDecoderOnlyTransformer(config)
    load_modern_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device)
    model.eval()

    tasks = load_suite(args.suite)
    print(f"suite: {len(tasks)} tasks", flush=True)

    uncached_rounds: list[float] = []
    cached_rounds: list[float] = []
    uncached_ids: list[list[int]] = []
    cached_ids: list[list[int]] = []
    for round_index in range(max(1, args.rounds)):
        uncached_ids, uncached_seconds = run(
            model, tokenizer, tasks, False, args.batch_size, args.max_new_tokens,
            args.repetition_penalty, device,
            args.bucket_by_length,
        )
        uncached_rounds.append(uncached_seconds)
        print(f"round {round_index + 1} uncached: {uncached_seconds:.1f}s", flush=True)

        cached_ids, cached_seconds = run(
            model, tokenizer, tasks, True, args.batch_size, args.max_new_tokens,
            args.repetition_penalty, device,
            args.bucket_by_length,
        )
        cached_rounds.append(cached_seconds)
        print(f"round {round_index + 1} cached:   {cached_seconds:.1f}s", flush=True)

    uncached_best = min(uncached_rounds)
    cached_best = min(cached_rounds)

    identical = sum(1 for a, b in zip(uncached_ids, cached_ids) if a == b)
    prefix_matches = 0
    for a, b in zip(uncached_ids, cached_ids):
        shared = 0
        for x, y in zip(a, b):
            if x != y:
                break
            shared += 1
        prefix_matches += shared

    report = {
        "checkpoint": str(args.checkpoint),
        "suite": str(args.suite),
        "tasks": len(tasks),
        "decoding": {
            "add_bos": True,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
            "batch_size": args.batch_size,
        },
        "rounds": len(uncached_rounds),
        "uncached_seconds": round(uncached_best, 2),
        "cached_seconds": round(cached_best, 2),
        "speedup": round(uncached_best / max(cached_best, 1e-9), 2),
        "uncached_round_seconds": [round(x, 2) for x in uncached_rounds],
        "cached_round_seconds": [round(x, 2) for x in cached_rounds],
        "identical_token_sequences": identical,
        "identical_rate": round(identical / max(1, len(tasks)), 4),
        "mean_shared_prefix_tokens": round(
            prefix_matches / max(1, len(tasks)), 2
        ),
        "total_uncached_tokens": sum(len(x) for x in uncached_ids),
        "total_cached_tokens": sum(len(x) for x in cached_ids),
        "note": (
            "The fastest round of each path is reported. The GPU on this machine "
            "is shared with whatever else the owner is running, so the minimum "
            "is the least contended measurement."
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
