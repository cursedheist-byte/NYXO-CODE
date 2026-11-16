"""Run the short, CUDA-measured NYXO-CODE Phase 5A technical pilot."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig, generate_text  # noqa: E402
from src.model.training import build_batch, set_seed  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training import Phase4TrainingConfig, run_training  # noqa: E402
from src.training.checkpointing import TrainingCheckpointManager  # noqa: E402
from src.training.data import DatasetManifest, SplitAssignment  # noqa: E402
from src.training.data.streaming import iter_token_batches  # noqa: E402


def _windows_memory() -> dict[str, int | None]:
    if platform.system() != "Windows":
        return {"ram_total_bytes": None, "ram_available_bytes": None}

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("memory_load", ctypes.c_uint32),
            ("total_phys", ctypes.c_uint64),
            ("avail_phys", ctypes.c_uint64),
            ("total_page", ctypes.c_uint64),
            ("avail_page", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("avail_virtual", ctypes.c_uint64),
            ("avail_extended", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "ram_total_bytes": int(status.total_phys),
                "ram_available_bytes": int(status.avail_phys),
            }
    except (AttributeError, OSError):
        pass
    return {"ram_total_bytes": None, "ram_available_bytes": None}


def _parameter_breakdown(config: ModelConfig) -> dict[str, int]:
    if config.vocab_size is None:
        raise ValueError("Parameter breakdown requires a resolved vocabulary size")
    hidden = config.embedding_dim
    ffn = config.feed_forward_dim
    token_embeddings = config.vocab_size * hidden
    positional_embeddings = config.max_sequence_length * hidden
    attention_qkv = config.num_layers * (3 * hidden * hidden)
    attention_output = config.num_layers * (hidden * hidden)
    attention_bias = config.num_layers * (4 * hidden) if config.bias else 0
    feed_forward_weights = config.num_layers * (hidden * ffn + ffn * hidden)
    feed_forward_bias = config.num_layers * (ffn + hidden) if config.bias else 0
    block_norms = config.num_layers * (4 * hidden)
    final_norm = 2 * hidden
    lm_head = 0 if config.tie_embeddings else config.vocab_size * hidden
    return {
        "token_embeddings": token_embeddings,
        "positional_embeddings": positional_embeddings,
        "attention_qkv_weights": attention_qkv,
        "attention_output_weights": attention_output,
        "attention_biases": attention_bias,
        "feed_forward_weights": feed_forward_weights,
        "feed_forward_biases": feed_forward_bias,
        "decoder_block_layer_norms": block_norms,
        "final_layer_norm": final_norm,
        "untied_lm_head": lm_head,
        "total_from_breakdown": sum(
            [
                token_embeddings,
                positional_embeddings,
                attention_qkv,
                attention_output,
                attention_bias,
                feed_forward_weights,
                feed_forward_bias,
                block_norms,
                final_norm,
                lm_head,
            ]
        ),
    }


def _measure_forward_backward(
    model: DecoderOnlyTransformer,
    tokenizer: NyxoTokenizer,
    config: ModelConfig,
    device: torch.device,
) -> dict[str, Any]:
    batch = next(
        iter_token_batches(
            ROOT / "datasets/processed/phase4_synthetic_v0_1_0/processed.jsonl",
            SplitAssignment.load(ROOT / "datasets/processed/phase4_synthetic_v0_1_0/split_assignment.json"),
            "train",
            tokenizer,
            batch_size=2,
            max_sequence_length=config.max_sequence_length,
        )
    )
    pad_id = tokenizer.special_token_id("<pad>")
    input_ids, targets, attention_mask = build_batch(
        [list(sequence) for sequence in batch.sequences],
        pad_token_id=pad_id,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    forward_start = time.perf_counter()
    output = model(input_ids, targets=targets, attention_mask=attention_mask)
    assert output.loss is not None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_start
    backward_start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    output.loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - backward_start
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    result: dict[str, Any] = {
        "measurement_type": "measured",
        "device": str(device),
        "batch_size": int(input_ids.shape[0]),
        "sequence_length": int(input_ids.shape[1]),
        "input_tokens": int(input_ids.numel()),
        "forward_seconds": forward_seconds,
        "backward_optimizer_step_seconds": backward_seconds,
        "loss": float(output.loss.item()),
        "gradient_tensor_count": len(gradients),
        "finite_gradients": all(torch.isfinite(gradient).all().item() for gradient in gradients),
    }
    if device.type == "cuda":
        result.update(
            {
                "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                "gpu_free_bytes_after_step": int(torch.cuda.mem_get_info(device)[0]),
            }
        )
    else:
        result.update(
            {
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
                "gpu_free_bytes_after_step": None,
            }
        )
    return result


def _checkpoint_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def _load_final_generation(
    checkpoint: Path,
    model_config: ModelConfig,
    tokenizer: NyxoTokenizer,
    device: torch.device,
) -> str:
    manager = TrainingCheckpointManager(checkpoint.parent, keep_last=20)
    manager.verify_integrity(checkpoint)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    metadata = payload["metadata"]
    if metadata["model_config"] != model_config.to_dict():
        raise ValueError("Final Phase 5A checkpoint model configuration mismatch")
    if metadata["tokenizer_vocab_size"] != tokenizer.vocab_size:
        raise ValueError("Final Phase 5A checkpoint tokenizer vocabulary mismatch")
    model = DecoderOnlyTransformer(model_config).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return generate_text(
        model,
        tokenizer,
        "def add(a, b):\n    ",
        max_new_tokens=8,
        temperature=0.0,
    )


def run_pilot(args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer_artifact)
    base_config = ModelConfig.load(args.model_config)
    resolved_config = base_config.resolve(
        tokenizer.vocab_size,
        tokenizer.special_token_id("<pad>"),
    )
    manifest = DatasetManifest.load(args.manifest)
    split = SplitAssignment.load(args.split)
    if not args.processed.is_file():
        raise FileNotFoundError(
            f"Processed approved fixture not found: {args.processed}. Run the Phase 4 preparation command first."
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    set_seed(resolved_config.seed)
    initialization_start = time.perf_counter()
    model = DecoderOnlyTransformer(resolved_config).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    initialization_seconds = time.perf_counter() - initialization_start
    model_measurement = _measure_forward_backward(model, tokenizer, resolved_config, device)
    training_config = Phase4TrainingConfig(
        epochs=1,
        batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        max_grad_norm=1.0,
        seed=resolved_config.seed,
        device=str(device),
        checkpoint_interval_steps=1,
        keep_last_checkpoints=10,
        scheduler="linear",
        warmup_steps=0,
        terminal_logging=True,
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    smoke_start = time.perf_counter()
    smoke = run_training(
        manifest=manifest,
        processed_path=args.processed,
        split_assignment=split,
        tokenizer=tokenizer,
        model_config=base_config,
        run_dir=args.run_dir / "smoke",
        config=training_config,
        project_root=ROOT,
        run_id="phase5a-5m-smoke",
    )
    smoke_seconds = time.perf_counter() - smoke_start
    interrupted = run_training(
        manifest=manifest,
        processed_path=args.processed,
        split_assignment=split,
        tokenizer=tokenizer,
        model_config=base_config,
        run_dir=args.run_dir / "recovery",
        config=training_config,
        project_root=ROOT,
        run_id="phase5a-5m-recovery",
        max_updates=2,
    )
    resumed = run_training(
        manifest=manifest,
        processed_path=args.processed,
        split_assignment=split,
        tokenizer=tokenizer,
        model_config=base_config,
        run_dir=args.run_dir / "recovery",
        config=training_config,
        project_root=ROOT,
        run_id="phase5a-5m-recovery",
        resume_from=interrupted.checkpoint_paths[-1],
    )
    final_checkpoint = Path(smoke.checkpoint_paths[-1])
    generation = _load_final_generation(final_checkpoint, resolved_config, tokenizer, device)
    reference_config = ModelConfig.load(ROOT / "configs/model/phase3_reference.json").resolve(
        tokenizer.vocab_size,
        tokenizer.special_token_id("<pad>"),
    )
    storage = shutil.disk_usage(ROOT)
    return {
        "schema_version": 1,
        "experiment_id": "phase5a-5m-technical-pilot-v0.1",
        "status": "completed",
        "scope": "technical synthetic-fixture pilot only",
        "external_data_acquired": False,
        "pretrained_weights_used": False,
        "large_scale_training_started": False,
        "model": {
            "config_path": str(args.model_config.relative_to(ROOT)).replace("\\", "/"),
            "config": resolved_config.to_dict(),
            "parameter_count": model.parameter_count(),
            "trainable_parameter_count": model.parameter_count(trainable_only=True),
            "parameter_breakdown": _parameter_breakdown(resolved_config),
            "initialization": "independent random initialization via ModelConfig.seed and forked Torch RNG",
            "seed": resolved_config.seed,
            "precision": str(next(model.parameters()).dtype),
        },
        "reference_comparison": {
            "reference_parameter_count": DecoderOnlyTransformer(reference_config).parameter_count(),
            "pilot_parameter_count": model.parameter_count(),
            "parameter_ratio": model.parameter_count() / DecoderOnlyTransformer(reference_config).parameter_count(),
            "reference_config": reference_config.to_dict(),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_total_bytes": int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else None,
            "gpu_free_bytes_at_report": int(torch.cuda.mem_get_info(0)[0]) if torch.cuda.is_available() else None,
            "disk_total_bytes": int(storage.total),
            "disk_free_bytes_after_pilot": int(storage.free),
            **_windows_memory(),
        },
        "initialization_measurement": {
            "measurement_type": "measured",
            "initialization_seconds": initialization_seconds,
            **model_measurement,
        },
        "training_configuration": training_config.to_dict(),
        "smoke_test": {
            "result": smoke.to_dict(),
            "duration_seconds": smoke_seconds,
            "final_checkpoint": str(final_checkpoint),
            "final_checkpoint_size_bytes": _checkpoint_size(final_checkpoint),
            "final_validation_loss": smoke.validation_loss_history[-1]["validation_loss"],
            "peak_gpu_allocated_bytes": model_measurement["gpu_peak_allocated_bytes"],
            "peak_gpu_reserved_bytes": model_measurement["gpu_peak_reserved_bytes"],
            "generation": generation,
        },
        "recovery_test": {
            "interrupted": interrupted.to_dict(),
            "resumed": resumed.to_dict(),
            "status": "passed" if resumed.completed and resumed.global_step == smoke.global_step else "failed",
            "exact_tensor_comparison": "not performed by pilot script; automated Phase 5A test covers it",
        },
        "data": {
            "manifest_id": manifest.manifest_id,
            "dataset_version": manifest.dataset_version,
            "fixture_limitation": "16 original synthetic samples; validates mechanics only and cannot establish coding intelligence",
            "production_corpus": False,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model/phase5a_5m.json")
    parser.add_argument("--tokenizer-artifact", type=Path, default=ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    parser.add_argument("--manifest", type=Path, default=ROOT / "configs/data/phase4_synthetic_manifest.json")
    parser.add_argument("--processed", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0/processed.jsonl")
    parser.add_argument("--split", type=Path, default=ROOT / "datasets/processed/phase4_synthetic_v0_1_0/split_assignment.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/phase5a_5m")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/model/phase5a_pilot_results.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results = run_pilot(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
