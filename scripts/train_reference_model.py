"""Train the tiny NYXO-CODE reference model on the original fixture."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
    DecoderOnlyTransformer,
    ModelConfig,
    TrainingConfig,
    save_checkpoint,
    set_seed,
    train_model,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but PyTorch reports CUDA unavailable")
    return device


def load_texts(path: Path) -> list[str]:
    return [
        json.loads(line)["text"]
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def split_sequences(sequences: list[list[int]], seed: int) -> tuple[list[list[int]], list[list[int]]]:
    if len(sequences) < 2:
        raise ValueError("Reference training fixture needs at least two sequences")
    ordered = list(sequences)
    random.Random(seed).shuffle(ordered)
    validation_size = max(1, len(ordered) // 4)
    return ordered[validation_size:], ordered[:validation_size]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-artifact", type=Path, default=ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/model/phase3_reference.json")
    parser.add_argument("--data", type=Path, default=ROOT / "tests/fixtures/reference_training_samples.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/phase3_reference_model.pt")
    parser.add_argument("--metrics", type=Path, default=ROOT / "configs/model/phase3_reference_training_results.json")
    parser.add_argument("--device", default=None, help="auto, cpu, or cuda[:index]; default uses config")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer_artifact)
    base_config = ModelConfig.load(args.config)
    seed = base_config.seed if args.seed is None else args.seed
    config = base_config.resolve(
        tokenizer.vocab_size,
        pad_token_id=tokenizer.special_token_id("<pad>"),
    )
    device = resolve_device(args.device or config.device)
    set_seed(seed)

    texts = load_texts(args.data)
    sequences = [tokenizer.encode(text, add_special_tokens=True) for text in texts]
    train_sequences, validation_sequences = split_sequences(sequences, seed)
    model = DecoderOnlyTransformer(config).to(device)
    training_config = TrainingConfig(
        learning_rate=args.learning_rate,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=seed,
    )
    metrics: dict[str, Any] = train_model(
        model,
        train_sequences,
        validation_sequences,
        tokenizer=tokenizer,
        config=training_config,
        device=device,
    )
    metrics.update(
        {
            "device": str(device),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "model_config": config.to_dict(),
            "tokenizer_version": tokenizer.config.version,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "fixture_path": str(args.data.relative_to(ROOT)).replace("\\", "/"),
            "train_sample_count": len(train_sequences),
            "validation_sample_count": len(validation_sequences),
            "parameter_count": model.parameter_count(),
        }
    )
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    save_checkpoint(
        args.checkpoint,
        model,
        tokenizer,
        step=int(metrics["steps"]),
        seed=seed,
        extra_metadata={"training_metrics_path": str(args.metrics.relative_to(ROOT)).replace("\\", "/")},
    )
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "metrics": str(args.metrics),
        "device": str(device),
        "parameter_count": model.parameter_count(),
        "train_loss_initial": metrics["train_loss_initial"],
        "train_loss_final": metrics["train_loss_final"],
        "validation_loss_final": metrics["validation_loss_final"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
