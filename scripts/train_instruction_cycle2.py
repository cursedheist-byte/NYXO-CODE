"""Cycle 2: instruction fine-tune of the 8K-vocabulary pretrained model.

Differences from Cycle 1:
  * 8K byte-level BPE tokenizer and its compatible 6.9M-parameter model.
  * Prompt tokens are masked out of the loss, so the model is optimized only on
    the response it is supposed to produce. Cycle 1 trained on the whole prompt
    plus response, which rewarded copying the template instead of answering.
  * Balanced instruction kinds and noise-filtered responses (v2 dataset).

No generated code is executed. The pretrain checkpoint is never modified.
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
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.model.training import set_seed  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import file_sha256  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402

PRETRAIN_RUN = ROOT / "studio/workspace/runs/phase7-cycle2-8k-ba170e7334af"
PRETRAIN_CHECKPOINT = PRETRAIN_RUN / "checkpoint_final.pt"
INSTRUCT_DIR = ROOT / "studio/workspace/datasets/nyxo-code-instruct-v2-8k"
DATASET_DIR = ROOT / "studio/workspace/datasets/9510e2bbd569455f800192021b8b498e"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
MODEL_CONFIG_PATH = ROOT / "configs/model/phase7_cycle2_8k.json"
RUNS_DIR = ROOT / "studio/workspace/runs"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(values: dict[str, Any]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _common_prefix_len(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _load_masked(
    path: Path,
    tokenizer: NyxoTokenizer,
    max_sequence_length: int,
    limit: int | None = None,
) -> list[tuple[list[int], int]]:
    """Return (token_ids, split) where split is the first response token.

    The first ``split`` targets are masked, so the loss covers the response
    only. Replay examples use split=1, which masks nothing.
    """

    items: list[tuple[list[int], int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if limit is not None and len(items) >= limit:
                break
            if not line.strip():
                continue
            record = json.loads(line)
            prompt_ids = tokenizer.encode(record["prompt"], add_special_tokens=True)
            full_ids = tokenizer.encode(record["text"], add_special_tokens=True)
            if len(full_ids) > max_sequence_length or len(full_ids) < 6:
                continue
            split = _common_prefix_len(prompt_ids, full_ids)
            if split >= len(full_ids) - 1:
                continue
            items.append((full_ids, split))
    return items


def _load_replay(
    path: Path,
    assignment: SplitAssignment,
    tokenizer: NyxoTokenizer,
    max_sequence_length: int,
    cap: int,
    seed: int,
) -> list[tuple[list[int], int]]:
    train_ids = {sample_id for sample_id, split in assignment.sample_to_split.items() if split == "train"}
    candidates: list[tuple[list[int], int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            if sample["sample_id"] not in train_ids:
                continue
            metadata = sample["metadata"]
            if metadata.get("programming_language") not in {"python", "javascript", "typescript"}:
                continue
            if metadata.get("content_type") not in {"source", "test"}:
                continue
            token_ids = tokenizer.encode(sample["text"], add_special_tokens=True)
            if 6 <= len(token_ids) <= max_sequence_length:
                candidates.append((token_ids, 1))
    random.Random(seed).shuffle(candidates)
    return candidates[:cap]


def _build_masked_batch(
    items: list[tuple[list[int], int]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids, _ in items)
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    for ids, split in items:
        padded = ids + [pad_token_id] * (width - len(ids))
        input_rows.append(padded[:-1])
        targets = padded[1:]
        # target[i] predicts ids[i+1]; mask every target before the response.
        for index in range(max(split - 1, 0)):
            targets[index] = pad_token_id
        target_rows.append(targets)
    input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
    targets = torch.tensor(target_rows, dtype=torch.long, device=device)
    mask = input_ids.ne(pad_token_id)
    return input_ids, targets, mask


@torch.no_grad()
def _evaluate_loss(
    model: DecoderOnlyTransformer,
    items: list[tuple[list[int], int]],
    *,
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> float:
    model.eval()
    losses: list[float] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        input_ids, targets, mask = _build_masked_batch(
            batch, pad_token_id=pad_token_id, device=device
        )
        output = model(input_ids, targets=targets, attention_mask=mask)
        assert output.loss is not None
        losses.append(float(output.loss.item()))
    return sum(losses) / len(losses)


def _write_sidecar(path: Path) -> str:
    digest = _sha256(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="utf-8"
    )
    return digest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=PRETRAIN_CHECKPOINT)
    parser.add_argument("--instruct-dir", type=Path, default=INSTRUCT_DIR)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--model-config", type=Path, default=MODEL_CONFIG_PATH)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-interval", type=int, default=250)
    parser.add_argument("--replay-examples", type=int, default=4000)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261106)
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if not args.baseline.is_file():
        raise FileNotFoundError(args.baseline)
    baseline_sha_before = _sha256(args.baseline)
    baseline_size = args.baseline.stat().st_size
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    model_config = ModelConfig.load(args.model_config).resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    assignment = SplitAssignment.load(args.dataset_dir / "split_assignment.json")
    assignment.validate()

    train_items = _load_masked(
        args.instruct_dir / "train.jsonl", tokenizer, model_config.max_sequence_length
    )
    validation_items = _load_masked(
        args.instruct_dir / "validation.jsonl", tokenizer, model_config.max_sequence_length
    )
    replay_items = _load_replay(
        args.dataset_dir / "deduplicated.jsonl",
        assignment,
        tokenizer,
        model_config.max_sequence_length,
        args.replay_examples,
        args.seed,
    )
    if not train_items or not validation_items:
        raise ValueError("Instruction train/validation sequences are empty")
    instruction_count = len(train_items)
    train_items.extend(replay_items)

    steps_per_epoch = math.ceil(len(train_items) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    run_config = {
        "cycle": "phase7-cycle2-8k-instruction",
        "pretrain_baseline": str(args.baseline.relative_to(ROOT)).replace("\\", "/"),
        "pretrain_baseline_sha256": baseline_sha_before,
        "instruct_dataset": "nyxo-code-instruct-v2-8k",
        "instruct_manifest_sha256": file_sha256(args.instruct_dir / "manifest.json"),
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "model_config": model_config.to_dict(),
        "loss_mask": "prompt_tokens_masked",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "replay_examples": args.replay_examples,
        "seed": args.seed,
        "max_steps": args.max_steps,
        "train_sequences": len(train_items),
        "instruction_train_sequences": instruction_count,
        "validation_sequences": len(validation_items),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
    }
    config_hash = _canonical_hash(run_config)
    run_id = args.run_id or f"phase7-cycle2-instruct-{config_hash[:12]}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists() and any(run_dir.glob("checkpoint_*.pt")):
        raise FileExistsError(f"Run directory already has checkpoints: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.baseline.resolve().parent == run_dir.resolve():
        raise ValueError("Refusing to write into the pretrain checkpoint directory")
    free_before = shutil.disk_usage(run_dir).free
    if free_before < 1_500_000_000:
        raise RuntimeError(f"Insufficient disk space: {free_before} bytes free")

    set_seed(args.seed)
    model = DecoderOnlyTransformer(model_config).to(device)
    metadata = load_checkpoint(args.baseline, model, tokenizer, map_location=device)
    if _sha256(args.baseline) != baseline_sha_before:
        raise RuntimeError("Pretrain checkpoint changed during loading")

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
    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    global_step = 0
    tokens_seen = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    initial_validation = _evaluate_loss(
        model,
        validation_items,
        pad_token_id=pad_token_id,
        batch_size=args.batch_size,
        device=device,
    )
    validation_history.append({"step": 0, "validation_loss": initial_validation})
    best_validation = initial_validation
    print(json.dumps({"event": "start", "run_id": run_id, "initial_validation_loss": initial_validation, "total_steps": total_steps}), flush=True)

    stop_reason = "completed"
    try:
        for epoch in range(args.epochs):
            model.train()
            order = list(range(len(train_items)))
            rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                if args.max_steps is not None and global_step >= args.max_steps:
                    stop_reason = "max_steps"
                    break
                batch = [train_items[index] for index in order[start : start + args.batch_size]]
                input_ids, targets, mask = _build_masked_batch(
                    batch, pad_token_id=pad_token_id, device=device
                )
                optimizer.zero_grad(set_to_none=True)
                output = model(input_ids, targets=targets, attention_mask=mask)
                assert output.loss is not None
                loss_value = float(output.loss.item())
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite loss at step {global_step + 1}: {loss_value}")
                output.loss.backward()
                clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                global_step += 1
                tokens_seen += sum(len(ids) for ids, _ in batch)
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
                        seed=args.seed,
                        extra_metadata={
                            "run_id": run_id,
                            "cycle": "phase7-cycle2-8k-instruction",
                            "config_hash": config_hash,
                            "pretrain_baseline_sha256": baseline_sha_before,
                            "instruct_dataset": "nyxo-code-instruct-v2-8k",
                            "split_id": assignment.split_id,
                        },
                    )
                    digest = _write_sidecar(path)
                    checkpoints.append({"path": str(path), "sha256": digest, "step": global_step})
                    print(json.dumps({"event": "checkpoint", "path": str(path), "sha256": digest}), flush=True)
            if stop_reason == "max_steps":
                break
            validation_loss = _evaluate_loss(
                model,
                validation_items,
                pad_token_id=pad_token_id,
                batch_size=args.batch_size,
                device=device,
            )
            validation_history.append({"step": global_step, "validation_loss": validation_loss})
            print(
                json.dumps(
                    {
                        "event": "validation",
                        "epoch": epoch + 1,
                        "step": global_step,
                        "validation_loss": validation_loss,
                    }
                ),
                flush=True,
            )
            if validation_loss < best_validation:
                best_validation = validation_loss
                path = run_dir / f"checkpoint_best_step_{global_step:08d}.pt"
                save_checkpoint(
                    path,
                    model,
                    tokenizer,
                    optimizer=optimizer,
                    step=global_step,
                    seed=args.seed,
                    extra_metadata={
                        "run_id": run_id,
                        "cycle": "phase7-cycle2-8k-instruction",
                        "config_hash": config_hash,
                        "pretrain_baseline_sha256": baseline_sha_before,
                        "selection": "best_instruction_validation_loss",
                        "validation_loss": validation_loss,
                    },
                )
                digest = _write_sidecar(path)
                checkpoints.append({"path": str(path), "sha256": digest, "step": global_step, "best": True})
                print(json.dumps({"event": "best_checkpoint", "path": str(path), "validation_loss": validation_loss}), flush=True)
    except Exception as exc:
        stop_reason = f"error:{type(exc).__name__}"
        (run_dir / "error.json").write_text(
            json.dumps({"error": str(exc), "step": global_step}, indent=2) + "\n",
            encoding="utf-8",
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
            seed=args.seed,
            extra_metadata={
                "run_id": run_id,
                "cycle": "phase7-cycle2-8k-instruction",
                "config_hash": config_hash,
                "pretrain_baseline_sha256": baseline_sha_before,
                "stop_reason": stop_reason,
            },
        )
        final_digest = _write_sidecar(final_path)
        checkpoints.append({"path": str(final_path), "sha256": final_digest, "step": global_step, "final": True})
        elapsed = time.perf_counter() - started
        baseline_sha_after = _sha256(args.baseline)
        if baseline_sha_after != baseline_sha_before:
            raise RuntimeError("Pretrain checkpoint changed during training")
        peak_memory = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        )
        summary = {
            "run_id": run_id,
            "status": stop_reason,
            "config": run_config,
            "config_hash": config_hash,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "pretrain_baseline": {
                "path": str(args.baseline.relative_to(ROOT)).replace("\\", "/"),
                "sha256_before": baseline_sha_before,
                "sha256_after": baseline_sha_after,
                "size_bytes": baseline_size,
                "unchanged": baseline_sha_before == baseline_sha_after,
            },
            "metadata_training_step": metadata.get("training_step"),
            "global_step": global_step,
            "tokens_seen": tokens_seen,
            "epochs_completed": history[-1]["epoch"] if history else 0,
            "initial_validation_loss": initial_validation,
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "best_validation_loss": best_validation,
            "validation_history": validation_history,
            "history": history,
            "checkpoints": checkpoints,
            "peak_cuda_memory_bytes": peak_memory,
            "elapsed_seconds": elapsed,
            "disk_free_before": free_before,
            "disk_free_after": shutil.disk_usage(run_dir).free,
            "execution": {
                "executed": False,
                "note": "Instruction fine-tuning only. No generated code was executed.",
            },
        }
        (run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"event": "finished", "run_id": run_id, "status": stop_reason, "best_validation_loss": best_validation, "final_train_loss": summary["final_train_loss"], "elapsed_seconds": elapsed}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
