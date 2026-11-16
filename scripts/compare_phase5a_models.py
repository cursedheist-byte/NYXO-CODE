"""Compare Phase 3 and Phase 5A models on the same approved validation split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig, generate_text  # noqa: E402
from src.model.training import build_batch  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.checkpointing import TrainingCheckpointManager  # noqa: E402
from src.training.data import DatasetManifest, SplitAssignment  # noqa: E402
from src.training.data.streaming import iter_token_batches  # noqa: E402


def validation_loss(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    processed: Path,
    split: SplitAssignment,
    device: torch.device,
) -> float:
    pad_id = tokenizer.special_token_id("<pad>")
    losses: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in iter_token_batches(
            processed,
            split,
            "validation",
            tokenizer,
            batch_size=2,
            max_sequence_length=model.config.max_sequence_length,
        ):
            input_ids, targets, attention_mask = build_batch(
                [list(sequence) for sequence in batch.sequences],
                pad_token_id=pad_id,
                device=device,
            )
            output = model(input_ids, targets=targets, attention_mask=attention_mask)
            assert output.loss is not None
            losses.append(float(output.loss.item()))
    if not losses:
        raise ValueError("Validation split is empty")
    return sum(losses) / len(losses)


def load_phase5a_model(
    checkpoint: Path,
    config: ModelConfig,
    tokenizer: NyxoTokenizer,
    device: torch.device,
) -> DecoderOnlyTransformer:
    manager = TrainingCheckpointManager(checkpoint.parent, keep_last=20)
    manager.verify_integrity(checkpoint)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    metadata = payload["metadata"]
    if metadata["model_config"] != config.to_dict():
        raise ValueError("Phase 5A checkpoint model configuration is incompatible")
    model = DecoderOnlyTransformer(config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model


def _measure_model(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    processed: Path,
    split: SplitAssignment,
    device: torch.device,
) -> dict[str, Any]:
    validation_start = time.perf_counter()
    loss = validation_loss(model, tokenizer, processed, split, device)
    validation_seconds = time.perf_counter() - validation_start
    generation_start = time.perf_counter()
    generated = generate_text(
        model,
        tokenizer,
        "def add(a, b):\n    ",
        max_new_tokens=8,
        temperature=0.0,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - generation_start
    return {
        "parameter_count": model.parameter_count(),
        "validation_loss": loss,
        "validation_seconds": validation_seconds,
        "generation_seconds": generation_seconds,
        "generation": generated,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/model/phase5a_comparison_results.json")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but unavailable")
    tokenizer = NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    processed = ROOT / "datasets/processed/phase4_synthetic_v0_1_0/processed.jsonl"
    split = SplitAssignment.load(ROOT / "datasets/processed/phase4_synthetic_v0_1_0/split_assignment.json")
    manifest = DatasetManifest.load(ROOT / "configs/data/phase4_synthetic_manifest.json")
    manifest.validate(require_approved=True)
    pilot_config = ModelConfig.load(ROOT / "configs/model/phase5a_5m.json").resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    reference_config = ModelConfig.load(ROOT / "configs/model/phase3_reference.json").resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    pilot = load_phase5a_model(args.checkpoint, pilot_config, tokenizer, device)
    reference = DecoderOnlyTransformer(reference_config).to(device)
    result = {
        "schema_version": 1,
        "comparison_type": "same approved validation split and tokenizer",
        "device": str(device),
        "manifest_id": manifest.manifest_id,
        "dataset_version": manifest.dataset_version,
        "split_id": split.split_id,
        "tokenizer_version": tokenizer.config.version,
        "reference_495k": _measure_model(reference, tokenizer, processed, split, device),
        "pilot_5m": _measure_model(pilot, tokenizer, processed, split, device),
        "capability_claim": "none; synthetic validation only",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
