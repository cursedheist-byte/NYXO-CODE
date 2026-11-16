"""Python specialization Cycle 1: mixed objective training on curriculum v1.

The dataset mixes three sample families:

* instruction   — instruction prompt + code/explanation response, prompt masked
* continuation  — partial unit prompt + remaining body, prompt masked
* pretrain      — complete Python unit, full causal loss

Pools are sampled with explicit probabilities so instruction adherence gets
enough exposure without discarding the sourced code. Loss always covers only
the response for masked families; EOS is the final target. No generated code is
executed. The starting weights are an NYXO-CODE checkpoint or a fresh
initialisation; no external pretrained weights are used.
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

from src.model import (  # noqa: E402
    DecoderOnlyTransformer,
    ModelConfig,
    save_checkpoint,
    tokenizer_artifact_id,
)
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.model.generation import generate_ids  # noqa: E402
from src.model.training import set_seed  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import file_sha256  # noqa: E402

DATASET_DIR = ROOT / "studio/workspace/datasets/nyxo-code-python-curriculum-v1"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
MODEL_CONFIG_PATH = ROOT / "configs/model/phase7_cycle2_8k.json"
RUNS_DIR = ROOT / "studio/workspace/runs"
MIN_FREE_DISK = 5_000_000_000
MIN_FREE_VRAM = 2_000_000_000
CONTEXT = 256
BUCKET_TOKENS = 64


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _canonical_hash(values: dict[str, Any]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_sidecar(path: Path) -> str:
    digest = _sha256_file(path)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _common_prefix(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def load_split(
    path: Path,
    tokenizer: NyxoTokenizer,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            ids = tokenizer.encode(record["text"], add_special_tokens=True)
            if len(ids) > CONTEXT or len(ids) < 4:
                raise ValueError(f"Sequence outside 4..{CONTEXT}: {record['sample_id']}")
            if ids[0] != bos or ids[-1] != eos:
                raise ValueError(f"Missing BOS/EOS: {record['sample_id']}")
            if ids.count(bos) != 1 or ids.count(eos) != 1:
                raise ValueError(f"Repeated special token: {record['sample_id']}")
            prompt_ids = tokenizer.encode(record["prompt"], add_special_tokens=True)
            split = _common_prefix(prompt_ids, ids) if record["prompt"] else 1
            if split >= len(ids) - 1:
                raise ValueError(f"Nothing left to learn after masking: {record['sample_id']}")
            task_type = record["task_type"]
            declared = record.get("pool")
            if declared in {"code", "continuation", "instruction", "task_pairs"}:
                pool = declared
            elif not record["prompt"]:
                pool = "code"
            elif task_type == "continuation":
                pool = "continuation"
            else:
                pool = "instruction"
            items.append(
                {
                    "sample_id": record["sample_id"],
                    "task_type": task_type,
                    "pool": pool,
                    "level": record["level"],
                    "prompt": record["prompt"],
                    "ids": ids,
                    "split": split,
                }
            )
            if limit is not None and len(items) >= limit:
                break
    return items


def build_masked_batch(
    items: list[dict[str, Any]],
    *,
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    widest = max(len(item["ids"]) for item in items)
    # Round the padded width up to a bucket so the CUDA caching allocator sees a
    # handful of tensor shapes instead of one per batch; unrounded widths
    # fragmented WDDM VRAM badly in the 29M pretraining run.
    width = min(CONTEXT, ((widest + BUCKET_TOKENS - 1) // BUCKET_TOKENS) * BUCKET_TOKENS)
    input_rows: list[list[int]] = []
    target_rows: list[list[int]] = []
    for item in items:
        padded = item["ids"] + [pad_token_id] * (width - len(item["ids"]))
        input_rows.append(padded[:-1])
        targets = padded[1:]
        for index in range(max(item["split"] - 1, 0)):
            targets[index] = pad_token_id
        target_rows.append(targets)
    input_ids = torch.tensor(input_rows, dtype=torch.long, device=device)
    targets = torch.tensor(target_rows, dtype=torch.long, device=device)
    mask = input_ids.ne(pad_token_id)
    return input_ids, targets, mask


@torch.no_grad()
def evaluate_loss(model, items, *, pad_token_id, batch_size, device) -> float:
    model.eval()
    losses: list[float] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        input_ids, targets, mask = build_masked_batch(batch, pad_token_id=pad_token_id, device=device)
        output = model(input_ids, targets=targets, attention_mask=mask)
        assert output.loss is not None
        losses.append(float(output.loss.item()))
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def probe_instruction(
    model,
    tokenizer: NyxoTokenizer,
    items: list[dict[str, Any]],
    *,
    device: torch.device,
    max_new_tokens: int = 64,
    add_bos: bool = True,
) -> dict[str, Any]:
    model.eval()
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    records = []
    for item in items:
        prompt_ids = tokenizer.encode(item["prompt"], add_special_tokens=False)
        if add_bos:
            prompt_ids = [bos, *prompt_ids]
        prompt_ids = prompt_ids[-(CONTEXT - 8):]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        generated = generate_ids(
            model,
            input_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        raw = generated[0, len(prompt_ids):].tolist()
        immediate = bool(raw) and raw[0] == eos
        new_ids = raw[: raw.index(eos)] if eos in raw else raw
        text = tokenizer.decode(new_ids)
        records.append(
            {
                "sample_id": item["sample_id"],
                "immediate_eos": immediate,
                "non_empty": bool(text.strip()),
                "tokens": len(new_ids),
            }
        )
    model.train()
    count = max(len(records), 1)
    return {
        "tasks": len(records),
        "non_empty_rate": round(sum(r["non_empty"] for r in records) / count, 4),
        "immediate_eos_rate": round(sum(r["immediate_eos"] for r in records) / count, 4),
        "mean_tokens": round(sum(r["tokens"] for r in records) / count, 2),
        "records": records,
    }


def main() -> int:
    global CONTEXT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint with optimizer state to resume from")
    parser.add_argument("--resume-best", type=float, default=None, help="Selection loss already achieved by the resumed run")
    parser.add_argument("--vram-fraction", type=float, default=None, help="Hard cap for this process's CUDA allocator")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--expected-parameters", type=int, default=None)
    parser.add_argument(
        "--selection",
        choices=["instruction", "validation"],
        default="instruction",
        help="Validation metric used to promote checkpoints",
    )
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--instruction-share", type=float, default=0.5)
    parser.add_argument("--continuation-share", type=float, default=0.25)
    parser.add_argument("--task-share", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=9091)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--cycle-name", default="phase7-python-cycle2-instruction-selection")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not 0.0 < args.instruction_share < 1.0:
        raise ValueError("instruction share must be between 0 and 1")
    if args.init_from is not None:
        args.init_from = args.init_from.resolve()
    if not 0.0 <= args.continuation_share < 1.0 - args.instruction_share + 1e-9:
        raise ValueError("continuation share leaves no room for code")
    if not 0.0 <= args.task_share < 1.0 - args.instruction_share - args.continuation_share + 1e-9:
        raise ValueError("task share leaves no room for code")
    code_share = 1.0 - args.instruction_share - args.continuation_share - args.task_share

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        free_vram, total_vram = torch.cuda.mem_get_info(device)
        if free_vram < MIN_FREE_VRAM:
            raise RuntimeError(f"Insufficient free VRAM: {free_vram} of {total_vram}")
    else:
        free_vram = total_vram = 0

    manifest = json.loads((args.dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("approved_for_training"):
        raise ValueError("Dataset manifest is not approved for training")
    for name in ("train.jsonl", "validation.jsonl"):
        path = args.dataset_dir / name
        expected = manifest["artifacts"][name]["sha256"]
        actual = _sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"{name} hash mismatch: {actual} != {expected}")

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    pad = tokenizer.special_token_id("<pad>")

    if args.resume is not None:
        args.resume = args.resume.resolve()
        if args.init_from is not None or args.model_config is not None:
            raise ValueError("Pass only --resume when resuming")
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model_config = ModelConfig.from_dict(payload["metadata"]["model_config"])
    elif args.init_from is not None:
        if args.model_config is not None:
            raise ValueError("Pass either --init-from or --model-config, not both")
        payload = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model_config = ModelConfig.from_dict(payload["metadata"]["model_config"])
    else:
        config_path = args.model_config or MODEL_CONFIG_PATH
        model_config = ModelConfig.load(config_path).resolve(tokenizer.vocab_size, pad)
    CONTEXT = model_config.max_sequence_length
    if device.type == "cuda" and args.vram_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device.index or torch.cuda.current_device())

    print(json.dumps({"event": "loading_sequences"}), flush=True)
    train_items = load_split(args.dataset_dir / "train.jsonl", tokenizer)
    validation_items = load_split(args.dataset_dir / "validation.jsonl", tokenizer)
    pools: dict[str, list[dict[str, Any]]] = {"instruction": [], "continuation": [], "code": [], "task_pairs": []}
    for item in train_items:
        pools[item["pool"]].append(item)
    requested = {
        "instruction": args.instruction_share,
        "continuation": args.continuation_share,
        "code": code_share,
        "task_pairs": args.task_share,
    }
    active = {name: weight for name, weight in requested.items() if weight > 0 and pools[name]}
    if not active:
        raise ValueError(f"No non-empty pool for requested shares: {requested}")
    total_share = sum(active.values())
    pool_shares = {name: weight / total_share for name, weight in active.items()}
    cumulative: list[tuple[float, str]] = []
    running = 0.0
    for name, share in pool_shares.items():
        running += share
        cumulative.append((running, name))
    probe_candidates = [item for item in validation_items if item["pool"] == "instruction"]
    probe_items = sorted(probe_candidates, key=lambda item: item["sample_id"])[:8]
    if not probe_items:
        raise ValueError("No validation instruction probes")
    instruction_validation = [item for item in validation_items if item["pool"] == "instruction"]

    run_config = {
        "cycle": args.cycle_name,
        "dataset": manifest.get("dataset_version", args.dataset_dir.name),
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest_sha256": file_sha256(args.dataset_dir / "manifest.json"),
        "train_sha256": manifest["artifacts"]["train.jsonl"]["sha256"],
        "validation_sha256": manifest["artifacts"]["validation.jsonl"]["sha256"],
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "vocab_size": tokenizer.vocab_size,
        "model_config": model_config.to_dict(),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "seed": args.seed,
        "instruction_share": args.instruction_share,
        "continuation_share": args.continuation_share,
        "task_share": args.task_share,
        "code_share": round(code_share, 4),
        "effective_pool_shares": {name: round(share, 4) for name, share in pool_shares.items()},
        "selection": args.selection,
        "train_records": len(train_items),
        "validation_records": len(validation_items),
        "pool_sizes": {name: len(items) for name, items in pools.items()},
        "init_from": _relative(args.resume or args.init_from) if (args.resume or args.init_from) else None,
        "init_sha256": _sha256_file(args.resume or args.init_from) if (args.resume or args.init_from) else None,
        "initialisation": (
            "resumed NYXO-CODE checkpoint"
            if args.resume
            else ("NYXO-CODE checkpoint" if args.init_from else "random; no pretrained weights")
        ),
        "resumed": args.resume is not None,
        "resume_best": args.resume_best,
        "loss_mask": "prompt tokens masked; EOS is the final target",
        "eos_policy": "one EOS after a complete response",
        "probe_tasks": [item["sample_id"] for item in probe_items],
    }
    config_hash = _canonical_hash(run_config)
    run_id = f"{args.cycle_name}-{config_hash[:12]}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists() and any(run_dir.glob("checkpoint_*.pt")):
        raise FileExistsError(f"Run directory already has checkpoints: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(run_dir).free
    if free_disk < MIN_FREE_DISK:
        raise RuntimeError(f"Insufficient disk space: {free_disk} bytes free")

    set_seed(args.seed)
    model = DecoderOnlyTransformer(model_config).to(device)
    if args.resume is None and args.init_from is not None:
        load_checkpoint(args.init_from, model, tokenizer)
        print(json.dumps({"event": "initialised", "from": str(args.init_from)}), flush=True)
    parameter_count = model.parameter_count()
    if args.expected_parameters is not None and parameter_count != args.expected_parameters:
        raise ValueError(f"Expected {args.expected_parameters} parameters, found {parameter_count}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    global_step = 0
    tokens_seen = 0
    tokens_seen_estimated = False
    resume_step = 0
    if args.resume is not None:
        metadata = load_checkpoint(args.resume, model, tokenizer, optimizer=optimizer)
        global_step = int(metadata.get("training_step", 0))
        resume_step = global_step
        extra = metadata.get("extra") or {}
        tokens_seen = int(extra.get("tokens_seen") or 0)
        if not tokens_seen:
            tokens_seen = int(global_step * 2612)
            tokens_seen_estimated = True
        print(
            json.dumps(
                {
                    "event": "resumed",
                    "from": str(args.resume),
                    "step": global_step,
                    "tokens_seen": tokens_seen,
                    "tokens_seen_estimated": tokens_seen_estimated,
                }
            ),
            flush=True,
        )

    # A resumed optimizer carries the checkpoint's initial_lr, which LambdaLR
    # would adopt as its base and silently ignore --learning-rate.
    for group in optimizer.param_groups:
        group["initial_lr"] = args.learning_rate

    def schedule(step: int) -> float:
        if args.warmup_steps and step < args.warmup_steps:
            return float(step + 1) / args.warmup_steps
        remaining = max(args.steps - step, 0)
        decay = max(args.steps - args.warmup_steps, 1)
        return max(0.0, remaining / decay)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    for _ in range(global_step):
        scheduler.step()
    rng = random.Random(args.seed if args.resume is None else args.seed + global_step)

    def sample_batch() -> list[dict[str, Any]]:
        batch = []
        for _ in range(args.batch_size):
            roll = rng.random()
            name = cumulative[-1][1]
            for boundary, candidate in cumulative:
                if roll < boundary:
                    name = candidate
                    break
            pool = pools[name]
            batch.append(pool[rng.randrange(len(pool))])
        return batch

    if args.dry_run:
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seconds: list[float] = []
        tokens: list[int] = []
        for iteration in range(7):
            batch = sample_batch()
            input_ids, targets, mask = build_masked_batch(batch, pad_token_id=pad, device=device)
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids, targets=targets, attention_mask=mask)
            assert output.loss is not None
            output.loss.backward()
            clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if iteration >= 2:
                seconds.append(time.perf_counter() - started)
                tokens.append(sum(len(item["ids"]) for item in batch))
        mean_seconds = sum(seconds) / len(seconds)
        probe = probe_instruction(model, tokenizer, probe_items, device=device)
        print(
            json.dumps(
                {
                    "event": "dry_run",
                    "measured_steps": len(seconds),
                    "mean_step_seconds": round(mean_seconds, 4),
                    "max_step_seconds": round(max(seconds), 4),
                    "tokens_per_second": round(sum(tokens) / sum(seconds), 1),
                    "estimated_seconds": round(mean_seconds * args.steps, 1),
                    "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                    "probe": {key: value for key, value in probe.items() if key != "records"},
                }
            ),
            flush=True,
        )
        return 0

    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    best_validation = args.resume_best if args.resume_best is not None else float("inf")
    no_improvement = 0
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        json.dumps(
            {
                "event": "start",
                "run_id": run_id,
                "parameter_count": parameter_count,
                "train_records": len(train_items),
                "validation_records": len(validation_items),
                "pool_sizes": {name: len(items) for name, items in pools.items()},
                "steps": args.steps,
                "train_tokens_per_epoch": sum(len(item["ids"]) for item in train_items),
                "free_disk": free_disk,
                "free_vram": free_vram,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "resumed_from": run_config["init_from"] if args.resume else None,
                "resume_step": resume_step,
                "tokens_seen": tokens_seen,
                "vram_fraction": args.vram_fraction,
                "bucket_tokens": BUCKET_TOKENS,
            }
        ),
        flush=True,
    )
    log_handle = (run_dir / "metrics.jsonl").open("w", encoding="utf-8")

    def run_validation() -> None:
        nonlocal best_validation, no_improvement
        validation_loss = evaluate_loss(
            model,
            validation_items,
            pad_token_id=pad,
            batch_size=args.batch_size,
            device=device,
        )
        # Mixed validation loss is dominated by raw-code entropy and plateaus
        # while instruction behaviour still improves; select on instruction loss.
        instruction_loss = evaluate_loss(
            model,
            instruction_validation,
            pad_token_id=pad,
            batch_size=args.batch_size,
            device=device,
        )
        probe = probe_instruction(model, tokenizer, probe_items, device=device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        entry = {
            "step": global_step,
            "validation_loss": validation_loss,
            "instruction_validation_loss": instruction_loss,
            "probe": {key: value for key, value in probe.items() if key != "records"},
            "vram_reserved_mb": int(torch.cuda.memory_reserved(device) // (1024 * 1024)) if device.type == "cuda" else 0,
        }
        validation_history.append(entry)
        log_handle.write(json.dumps({"event": "validation", **entry}) + "\n")
        log_handle.flush()
        print(
            json.dumps(
                {
                    "event": "validation",
                    "step": global_step,
                    "validation_loss": round(validation_loss, 6),
                    "instruction_validation_loss": round(instruction_loss, 6),
                    "probe_non_empty": probe["non_empty_rate"],
                    "probe_immediate_eos": probe["immediate_eos_rate"],
                    "probe_mean_tokens": probe["mean_tokens"],
                }
            ),
            flush=True,
        )
        if args.selection == "instruction":
            selection_loss = instruction_loss
        else:
            selection_loss = validation_loss
        if selection_loss < best_validation - args.min_delta:
            best_validation = selection_loss
            no_improvement = 0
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
                    "cycle": args.cycle_name,
                    "config_hash": config_hash,
                    "selection": f"{args.selection}_validation_loss",
                    "selection_loss": selection_loss,
                    "validation_loss": validation_loss,
                    "instruction_validation_loss": instruction_loss,
                    "dataset_id": manifest["dataset_id"],
                    "init_from": run_config["init_from"],
                    "tokens_seen": tokens_seen,
                },
            )
            digest = _write_sidecar(path)
            checkpoints.append({"path": str(path), "sha256": digest, "step": global_step, "best": True})
            print(json.dumps({"event": "best_checkpoint", "path": str(path), "selection_loss": selection_loss}), flush=True)
        else:
            no_improvement += 1

    stop_reason = "completed"
    try:
        model.train()
        while global_step < args.steps:
            batch = sample_batch()
            input_ids, targets, mask = build_masked_batch(batch, pad_token_id=pad, device=device)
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
            tokens_seen += sum(len(item["ids"]) for item in batch)
            history.append(
                {
                    "step": global_step,
                    "train_loss": loss_value,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "instruction_share": round(
                        sum(1 for item in batch if item["pool"] == "instruction") / len(batch), 3
                    ),
                }
            )
            if global_step % args.log_interval == 0 or global_step == 1:
                record = {
                    "event": "step",
                    "step": global_step,
                    "steps": args.steps,
                    "train_loss": round(loss_value, 6),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "tokens_seen": tokens_seen,
                    "vram_reserved_mb": int(torch.cuda.memory_reserved(device) // (1024 * 1024)) if device.type == "cuda" else 0,
                    "vram_allocated_mb": int(torch.cuda.memory_allocated(device) // (1024 * 1024)) if device.type == "cuda" else 0,
                }
                log_handle.write(json.dumps(record) + "\n")
                log_handle.flush()
                print(json.dumps(record), flush=True)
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
                        "cycle": args.cycle_name,
                        "config_hash": config_hash,
                        "dataset_id": manifest["dataset_id"],
                        "tokens_seen": tokens_seen,
                    },
                )
                checkpoints.append({"path": str(path), "sha256": _write_sidecar(path), "step": global_step})
                print(json.dumps({"event": "checkpoint", "path": str(path)}), flush=True)
            if global_step % args.validation_interval == 0:
                run_validation()
                if no_improvement >= args.patience:
                    stop_reason = "validation_plateau"
                    break
        if stop_reason == "completed" and global_step % args.validation_interval != 0:
            run_validation()
    except Exception as exc:
        stop_reason = f"error:{type(exc).__name__}"
        (run_dir / "error.json").write_text(
            json.dumps({"error": str(exc), "step": global_step}, indent=2) + "\n",
            encoding="utf-8",
        )
        raise
    finally:
        log_handle.close()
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
                "cycle": args.cycle_name,
                "config_hash": config_hash,
                "stop_reason": stop_reason,
                "dataset_id": manifest["dataset_id"],
                "tokens_seen": tokens_seen,
                "tokens_seen_estimated": tokens_seen_estimated,
            },
        )
        checkpoints.append(
            {"path": str(final_path), "sha256": _write_sidecar(final_path), "step": global_step, "final": True}
        )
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
            "tokens_seen_estimated": tokens_seen_estimated,
            "resumed_from": run_config["init_from"] if args.resume else None,
            "resume_step": resume_step,
            "best_validation_loss": best_validation if math.isfinite(best_validation) else None,
            "validation_history": validation_history,
            "history": history,
            "checkpoints": checkpoints,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "elapsed_seconds": elapsed,
            "disk_free_before": free_disk,
            "disk_free_after": shutil.disk_usage(run_dir).free,
            "execution": {"executed": False, "note": "Training only. No generated code was executed."},
        }
        (run_dir / "run.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "event": "finished",
                    "run_id": run_id,
                    "status": stop_reason,
                    "step": global_step,
                    "best_validation_loss": summary["best_validation_loss"],
                    "elapsed_seconds": round(elapsed, 2),
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
