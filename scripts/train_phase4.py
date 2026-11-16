"""Run the Phase 4 restartable pipeline on an approved processed manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import ModelConfig  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training import Phase4TrainingConfig, run_training  # noqa: E402
from src.training.data import DatasetManifest, SplitAssignment  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/data/phase4_synthetic_manifest.json")
    parser.add_argument("--processed", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0/processed.jsonl")
    parser.add_argument("--split", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0/split_assignment.json")
    parser.add_argument("--tokenizer-artifact", type=Path, default=ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model/phase3_reference.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/phase4_synthetic")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=1)
    parser.add_argument("--max-updates", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer_artifact)
    manifest = DatasetManifest.load(args.manifest)
    split = SplitAssignment.load(args.split)
    config = Phase4TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        device=args.device,
        checkpoint_interval_steps=args.checkpoint_interval_steps,
    )
    result = run_training(
        manifest=manifest,
        processed_path=args.processed,
        split_assignment=split,
        tokenizer=tokenizer,
        model_config=ModelConfig.load(args.model_config),
        run_dir=args.run_dir,
        config=config,
        project_root=ROOT,
        resume_from=args.resume_from,
        max_updates=args.max_updates,
    )
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
