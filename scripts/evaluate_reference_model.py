"""Evaluate a saved tiny NYXO-CODE reference checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig, evaluate_model, load_checkpoint  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but PyTorch reports CUDA unavailable")
    return device


def load_texts(path: Path) -> list[str]:
    return [json.loads(line)["text"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/phase3_reference_model.pt")
    parser.add_argument("--tokenizer-artifact", type=Path, default=ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    parser.add_argument("--data", type=Path, default=ROOT / "tests/fixtures/reference_training_samples.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/model/phase3_reference_evaluation.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer_artifact)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(checkpoint["metadata"]["model_config"])
    device = resolve_device(args.device if args.device != "auto" else config.device)
    initialization_start = time.perf_counter()
    model = DecoderOnlyTransformer(config)
    initialization_seconds = time.perf_counter() - initialization_start
    metadata = load_checkpoint(args.checkpoint, model, tokenizer, map_location=device)
    model.to(device)
    sequences = [tokenizer.encode(text, add_special_tokens=True) for text in load_texts(args.data)]
    validation_size = max(1, len(sequences) // 4)
    validation_sequences = sequences[:validation_size]
    result = evaluate_model(
        model,
        tokenizer,
        validation_sequences,
        device=device,
        prompt="def add(a, b):\n    ",
        max_new_tokens=args.max_new_tokens,
        model_initialization_seconds=initialization_seconds,
        checkpoint_size_bytes=args.checkpoint.stat().st_size,
    )
    result.update({
        "checkpoint_metadata": metadata,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
