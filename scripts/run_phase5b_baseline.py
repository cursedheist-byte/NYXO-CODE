"""Run the honest Phase 5B baseline on the preserved Phase 5A checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation import EvaluationTask, run_evaluation, validate_evaluation_tasks  # noqa: E402
from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.training.checkpointing import TrainingCheckpointManager  # noqa: E402
from src.training.data import DatasetManifest  # noqa: E402
from src.training.data.manifest import file_sha256  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402


def _load_tasks(path: Path) -> tuple[EvaluationTask, ...]:
    tasks = [EvaluationTask.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return tuple(tasks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt",
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=ROOT / "configs/evaluation/phase5b_synthetic_tasks.jsonl",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "configs/data/phase5b_evaluation_manifest.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "configs/evaluation/phase5b_baseline_results.json",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Phase 5A checkpoint not found: {args.checkpoint}")

    manifest = DatasetManifest.load(args.manifest)
    manifest.validate(require_approved=False)
    source = manifest.source("phase5b-original-evaluation")
    source_path = (ROOT / source.source_locator).resolve()
    if file_sha256(source_path) != source.content_hash:
        raise ValueError("Evaluation fixture hash does not match its manifest")
    tasks = validate_evaluation_tasks(_load_tasks(args.tasks), manifest, expected_split="test")

    tokenizer = NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    model_config = ModelConfig.load(ROOT / "configs/model/phase5a_5m.json").resolve(
        tokenizer.vocab_size,
        tokenizer.special_token_id("<pad>"),
    )
    manager = TrainingCheckpointManager(args.checkpoint.parent, keep_last=20)
    manager.verify_integrity(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    metadata = payload.get("metadata", {})
    if metadata.get("model_config") != model_config.to_dict():
        raise ValueError("Checkpoint model configuration does not match Phase 5A configuration")
    if metadata.get("tokenizer_version") != tokenizer.config.version:
        raise ValueError("Checkpoint tokenizer version does not match the approved tokenizer")
    model = DecoderOnlyTransformer(model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])

    run = run_evaluation(
        model,
        tokenizer,
        tasks,
        checkpoint_path=args.checkpoint,
        decoding={"max_new_tokens": 16, "temperature": 0.0, "top_k": None},
    )
    result = run.to_dict()
    result.update(
        {
            "manifest_id": manifest.manifest_id,
            "dataset_version": manifest.dataset_version,
            "task_file": str(args.tasks.relative_to(ROOT)).replace("\\", "/"),
            "task_file_sha256": file_sha256(args.tasks),
            "manifest_file_sha256": file_sha256(args.manifest),
            "task_count": len(tasks),
            "evaluation_scope": "original synthetic fixture; harness validation only",
            "capability_claim": "none; outputs are a baseline record, not evidence of coding intelligence",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
