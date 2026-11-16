"""Cycle 2: pretrain a fresh model on corpus v2 with the 8K tokenizer.

The baseline 512 tokenizer and every historical checkpoint are read-only. This
run starts from randomly initialised weights; no pretrained or historical
weights are loaded because the vocabulary is incompatible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig, save_checkpoint, tokenizer_artifact_id  # noqa: E402
from src.model.training import build_batch, set_seed  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402

DATASET_DIR = ROOT / "studio/workspace/datasets/9510e2bbd569455f800192021b8b498e"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
MODEL_CONFIG_PATH = ROOT / "configs/model/phase7_cycle2_8k.json"
RUNS_DIR = ROOT / "studio/workspace/runs"
MIN_FREE_DISK = 2_000_000_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(values: dict[str, Any]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_sidecar(path: Path) -> str:
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _load_split_sequences(
    path: Path,
    assignment: SplitAssignment,
    split: str,
    tokenizer: NyxoTokenizer,
    limit: int,
    max_length: int,
) -> list[list[int]]:
    wanted = {sid for sid, value in assignment.sample_to_split.items() if value == split}
    sequences: list[list[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["sample_id"] not in wanted:
                continue
            token_ids = tokenizer.encode(record["text"], add_special_tokens=True)
            if not 4 <= len(token_ids) <= max_length:
                continue
            sequences.append(token_ids)
            if limit and len(sequences) >= limit:
                break
    return sequences


@torch.no_grad()
def _evaluate_loss(model, sequences, *, pad_token_id: int, batch_size: int, device) -> float:
    model.eval()
    losses: list[float] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size]
        input_ids, targets, mask = build_batch(batch, pad_token_id=pad_token_id, device=device)
        output = model(input_ids, targets=targets, attention_mask=mask)
        assert output.loss is not None
        losses.append(float(output.loss.item()))
    return sum(losses) / len(losses)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--model-config", type=Path, default=MODEL_CONFIG_PATH)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--validation-limit", type=int, default=4000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    model_config = ModelConfig.load(args.model_config).resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    assignment = SplitAssignment.load(args.dataset_dir / "split_assignment.json")
    assignment.validate()

    print(json.dumps({"event": "loading_sequences", "split": "train"}), flush=True)
    train_sequences = _load_split_sequences(
        args.dataset_dir / "deduplicated.jsonl",
        assignment,
        "train",
        tokenizer,
        limit=0,
        max_length=model_config.max_sequence_length,
    )
    validation_sequences = _load_split_sequences(
        args.dataset_dir / "deduplicated.jsonl",
        assignment,
        "validation",
        tokenizer,
        limit=args.validation_limit,
        max_length=model_config.max_sequence_length,
    )
    if not train_sequences or not validation_sequences:
        raise ValueError("Empty train or validation sequences")
    steps_per_epoch = math.ceil(len(train_sequences) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    run_config = {
        "cycle": "phase7-cycle2-pretrain-8k",
        "dataset": "nyxo-code-coding-corpus-v2 train split (re-tokenized)",
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "model_config": model_config.to_dict(),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "seed": model_config.seed,
        "train_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "initialisation": "random; no pretrained or historical weights",
    }
    config_hash = _canonical_hash(run_config)
    run_id = f"phase7-cycle2-8k-{config_hash[:12]}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists() and any(run_dir.glob("checkpoint_*.pt")):
        raise FileExistsError(f"Run directory already has checkpoints: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    free_before = shutil.disk_usage(run_dir).free
    if free_before < MIN_FREE_DISK:
        raise RuntimeError(f"Insufficient disk space: {free_before} bytes free")

    set_seed(model_config.seed)
    model = DecoderOnlyTransformer(model_config).to(device)
    parameter_count = model.parameter_count()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    def schedule(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / args.warmup_steps
        remaining = max(total_steps - step, 0)
        decay = max(total_steps - args.warmup_steps, 1)
        return max(0.0, remaining / decay)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    pad_token_id = tokenizer.special_token_id("<pad>")
    rng = random.Random(model_config.seed)
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    global_step = 0
    tokens_seen = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    print(
        json.dumps(
            {
                "event": "start",
                "run_id": run_id,
                "parameter_count": parameter_count,
                "train_sequences": len(train_sequences),
                "total_steps": total_steps,
            }
        ),
        flush=True,
    )

    stop_reason = "completed"
    try:
        for epoch in range(args.epochs):
            model.train()
            order = list(range(len(train_sequences)))
            rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_reason = "max_steps"
                    break
                indices = order[start : start + args.batch_size]
                batch = [train_sequences[index] for index in indices]
                input_ids, targets, mask = build_batch(batch, pad_token_id=pad_token_id, device=device)
                optimizer.zero_grad(set_to_none=True)
                output = model(input_ids, targets=targets, attention_mask=mask)
                assert output.loss is not None
                loss_value = float(output.loss.item())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite loss at step {global_step + 1}")
                output.loss.backward()
                clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                global_step += 1
                tokens_seen += sum(len(sequence) for sequence in batch)
                history.append(
                    {
                        "epoch": epoch + 1,
                        "step": global_step,
                        "train_loss": loss_value,
                        "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    }
                )
                if global_step % args.log_interval == 0 or global_step == 1:
                    print(
                        json.dumps(
                            {
                                "event": "step",
                                "step": global_step,
                                "total_steps": total_steps,
                                "train_loss": round(loss_value, 6),
                                "lr": float(optimizer.param_groups[0]["lr"]),
                            }
                        ),
                        flush=True,
                    )
                if global_step % args.checkpoint_interval == 0:
                    path = run_dir / f"checkpoint_step_{global_step:08d}.pt"
                    save_checkpoint(
                        path,
                        model,
                        tokenizer,
                        optimizer=optimizer,
                        step=global_step,
                        seed=model_config.seed,
                        extra_metadata={
                            "run_id": run_id,
                            "cycle": "phase7-cycle2-pretrain-8k",
                            "config_hash": config_hash,
                        },
                    )
                    digest = _write_sidecar(path)
                    checkpoints.append({"path": str(path), "sha256": digest, "step": global_step})
                    print(json.dumps({"event": "checkpoint", "path": str(path)}), flush=True)
            if stop_reason == "max_steps":
                break
            validation_loss = _evaluate_loss(
                model,
                validation_sequences,
                pad_token_id=pad_token_id,
                batch_size=args.batch_size,
                device=device,
            )
            validation_history.append({"step": global_step, "validation_loss": validation_loss})
            print(
                json.dumps(
                    {"event": "validation", "epoch": epoch + 1, "step": global_step, "validation_loss": validation_loss}
                ),
                flush=True,
            )
    except Exception as exc:
        stop_reason = f"error:{type(exc).__name__}"
        (run_dir / "error.json").write_text(
            json.dumps({"error": str(exc), "step": global_step}, indent=2) + "\n", encoding="utf-8"
        )
        raise
    finally:
        final_path = run_dir / "checkpoint_final.pt"
        save_checkpoint(
            final_path,
            model,
            tokenizer,
            optimizer=optimizer,
            step=global_step,
            seed=model_config.seed,
            extra_metadata={"run_id": run_id, "cycle": "phase7-cycle2-pretrain-8k", "config_hash": config_hash},
        )
        checkpoints.append({"path": str(final_path), "sha256": _write_sidecar(final_path), "step": global_step, "final": True})
        elapsed = time.perf_counter() - started
        summary = {
            "run_id": run_id,
            "status": stop_reason,
            "config": run_config,
            "config_hash": config_hash,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "parameter_count": parameter_count,
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "validation_history": validation_history,
            "history": history,
            "checkpoints": checkpoints,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "elapsed_seconds": elapsed,
            "disk_free_before": free_before,
            "disk_free_after": shutil.disk_usage(run_dir).free,
            "execution": {"executed": False, "note": "Pretraining only. No generated code was executed."},
        }
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "event": "finished",
                    "run_id": run_id,
                    "status": stop_reason,
                    "steps": global_step,
                    "validation_loss": validation_history[-1]["validation_loss"] if validation_history else None,
                    "elapsed_seconds": elapsed,
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
