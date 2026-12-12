"""Create a reproducible modern-model config near a requested parameter count.

Example:
    python scripts/create_model_config.py --target 300M --output configs/model/modern_300m_ctx1024.json
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model.modern.config import ModernModelConfig, swiglu_hidden_dim


def parse_target(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMB]?)\s*", value, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError("use an integer or a size such as 100M, 300M, or 1B")
    scale = {"": 1, "K": 1_000, "M": 1_000_000, "B": 1_000_000_000}[match.group(2).upper()]
    return int(float(match.group(1)) * scale)


def choose_config(target: int, vocab_size: int, context_length: int, kv_heads: int) -> ModernModelConfig:
    candidates: list[tuple[float, ModernModelConfig]] = []
    for width in range(256, 4097, 128):
        heads = width // 64
        kv = min(kv_heads, heads)
        while heads % kv:
            kv -= 1
        ffn = swiglu_hidden_dim(width, multiple_of=128)
        for layers in range(2, 129):
            config = ModernModelConfig(
                num_layers=layers,
                num_heads=heads,
                num_kv_heads=kv,
                embedding_dim=width,
                ffn_hidden_dim=ffn,
                max_sequence_length=context_length,
                vocab_size=vocab_size,
            )
            count = config.parameter_count()
            relative_error = abs(count - target) / target
            shape_penalty = abs(math.log(layers / max(1.0, width / 48)))
            candidates.append((relative_error + 0.05 * shape_penalty, config))
    return min(candidates, key=lambda item: item[0])[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, type=parse_target, help="target size, e.g. 100M, 300M, 1B")
    parser.add_argument("--vocab-size", type=int, default=32_768)
    parser.add_argument("--context-length", type=int, default=1_024)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--max-relative-error", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True, help="path for the generated JSON config")
    args = parser.parse_args()

    if args.target < 1 or args.vocab_size < 1 or args.context_length < 1 or args.kv_heads < 1:
        parser.error("target, vocabulary, context length, and KV heads must be positive")
    if not 0 <= args.max_relative_error < 1:
        parser.error("--max-relative-error must be between 0 and 1")

    config = choose_config(args.target, args.vocab_size, args.context_length, args.kv_heads)
    count = config.parameter_count()
    relative_error = abs(count - args.target) / args.target
    if relative_error > args.max_relative_error:
        parser.error(
            f"closest architecture is {count:,} parameters ({relative_error:.1%} from target); "
            "increase --max-relative-error or change the target"
        )

    destination = config.save(args.output)
    print(
        f"Saved {destination}\n"
        f"parameters={count:,} target={args.target:,} error={relative_error:.2%}\n"
        f"layers={config.num_layers} width={config.embedding_dim} heads={config.num_heads} "
        f"kv_heads={config.num_kv_heads} ffn={config.ffn_hidden_dim} "
        f"vocab={config.vocab_size} context={config.max_sequence_length}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
