"""Cycle 4: fresh 6.9M pretraining on corpus v3.

Corpus v3 contains one complete syntactic unit per sequence, so ``<bos>`` and
``<eos>`` are only placed at genuine unit boundaries. No pretrained or
historical weights are loaded. Validation is measured on held-out sources, and
each validation also probes first-token EOS, immediate EOS, non-empty output
and code continuation, so progress is not judged by loss alone.
"""

from __future__ import annotations

import argparse
import ast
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
from torch.nn import functional as F
from torch.nn.utils import clip_grad_norm_

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig, save_checkpoint, tokenizer_artifact_id  # noqa: E402
from src.model.generation import generate_ids  # noqa: E402
from src.model.training import build_batch, set_seed  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import file_sha256  # noqa: E402

DATASET_DIR = ROOT / "studio/workspace/datasets/nyxo-code-corpus-v3-8k"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
MODEL_CONFIG_PATH = ROOT / "configs/model/phase7_cycle2_8k.json"
PROBE_PATH = ROOT / "docs/evaluation/phase7_regression_probe_prompts.json"
RUNS_DIR = ROOT / "studio/workspace/runs"
MIN_FREE_DISK = 5_000_000_000
MIN_FREE_VRAM = 2_000_000_000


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


def _load_sequences(
    path: Path,
    tokenizer: NyxoTokenizer,
    max_length: int,
    limit: int | None,
    bos: int,
    eos: int,
) -> list[list[int]]:
    sequences: list[list[int]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if not record["metadata"].get("complete_unit") or not record["metadata"].get("fits_context"):
                raise ValueError(f"Non-trainable record in split file: {record['sample_id']}")
            token_ids = tokenizer.encode(record["text"], add_special_tokens=True)
            if not 4 <= len(token_ids) <= max_length:
                raise ValueError(
                    f"Sequence length {len(token_ids)} outside 4..{max_length}: {record['sample_id']}"
                )
            if token_ids[0] != bos or token_ids[-1] != eos:
                raise ValueError(f"Missing BOS/EOS boundary: {record['sample_id']}")
            if token_ids.count(eos) != 1 or token_ids.count(bos) != 1:
                raise ValueError(f"Internal special token: {record['sample_id']}")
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


def _delimiter_balanced(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    quote: str | None = None
    escaped = False
    for char in text:
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {'"', "'", "`"}:
            quote = char
        elif char in "([{":
            stack.append(char)
        elif char in ")]}":
            if not stack or stack.pop() != pairs[char]:
                return False
    return not stack and quote is None


@torch.no_grad()
def _probe(
    model,
    tokenizer: NyxoTokenizer,
    tasks: list[dict[str, Any]],
    *,
    device,
    context: int,
    max_new_tokens: int,
    add_bos: bool,
) -> dict[str, Any]:
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    was_training = model.training
    model.eval()
    records = []
    for task in tasks:
        prompt_ids = tokenizer.encode(task["prompt"], add_special_tokens=False)
        if add_bos:
            prompt_ids = [bos, *prompt_ids]
        if len(prompt_ids) > context - 8:
            prompt_ids = prompt_ids[-(context - 8) :]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        budget = max(0, min(max_new_tokens, context - len(prompt_ids)))
        logits = model(input_ids).logits[0, -1]
        eos_probability = float(F.softmax(logits, dim=-1)[eos].item())
        first_token_is_eos = int(torch.argmax(logits).item()) == eos
        generated = generate_ids(
            model,
            input_ids,
            max_new_tokens=budget,
            eos_token_id=eos,
            temperature=0.0,
            repetition_penalty=1.0,
        )
        new_ids = generated[0, len(prompt_ids) :].tolist()
        if eos in new_ids:
            new_ids = new_ids[: new_ids.index(eos)]
        continuation = tokenizer.decode(new_ids)
        syntax_ok: bool | None = None
        if task["language"] == "python":
            try:
                ast.parse(task["prompt"] + continuation)
                syntax_ok = True
            except SyntaxError:
                syntax_ok = False
        elif task["language"] in {"javascript", "typescript"}:
            syntax_ok = _delimiter_balanced(task["prompt"] + continuation)
        records.append(
            {
                "task_id": task["task_id"],
                "language": task["language"],
                "kind": task["kind"],
                "prompt_tokens": len(prompt_ids),
                "eos_probability": round(eos_probability, 6),
                "first_token_is_eos": first_token_is_eos,
                "immediate_eos": bool(new_ids) and first_token_is_eos,
                "non_empty": bool(continuation.strip()),
                "continuation_tokens": len(new_ids),
                "syntax_ok": syntax_ok,
            }
        )
    if was_training:
        model.train()
    count = len(records)
    return {
        "add_bos": add_bos,
        "tasks": count,
        "first_token_eos_rate": round(sum(r["first_token_is_eos"] for r in records) / count, 4) if count else None,
        "immediate_eos_rate": round(sum(r["immediate_eos"] for r in records) / count, 4) if count else None,
        "non_empty_rate": round(sum(r["non_empty"] for r in records) / count, 4) if count else None,
        "mean_eos_probability": round(sum(r["eos_probability"] for r in records) / count, 6) if count else None,
        "mean_continuation_tokens": round(sum(r["continuation_tokens"] for r in records) / count, 2) if count else None,
        "syntax_ok_rate": round(
            sum(1 for r in records if r["syntax_ok"]) / max(sum(1 for r in records if r["syntax_ok"] is not None), 1),
            4,
        ) if count else None,
        "records": records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--model-config", type=Path, default=MODEL_CONFIG_PATH)
    parser.add_argument("--probe-tasks", type=Path, default=PROBE_PATH)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument("--validation-interval", type=int, default=1000)
    parser.add_argument("--validation-limit", type=int, default=4000)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--seed", type=int, default=8080)
    parser.add_argument("--dry-run", action="store_true", help="3 steps + probes, no checkpoints, then exit")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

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
        actual = file_sha256(path)
        if actual != expected:
            raise RuntimeError(f"{name} hash mismatch: {actual} != {expected}")

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.vocab_size != 8192:
        raise ValueError(f"Expected the 8K tokenizer, found vocab {tokenizer.vocab_size}")
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    model_config = ModelConfig.load(args.model_config).resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    if model_config.max_sequence_length != 256:
        raise ValueError("Cycle 4 controlled experiment requires the 256-token context")

    print(json.dumps({"event": "loading_sequences"}), flush=True)
    train_sequences = _load_sequences(
        args.dataset_dir / "train.jsonl",
        tokenizer,
        model_config.max_sequence_length,
        limit=None,
        bos=bos,
        eos=eos,
    )
    validation_sequences = _load_sequences(
        args.dataset_dir / "validation.jsonl",
        tokenizer,
        model_config.max_sequence_length,
        limit=args.validation_limit,
        bos=bos,
        eos=eos,
    )
    if not train_sequences or not validation_sequences:
        raise ValueError("Empty train or validation sequences")
    probe_doc = json.loads(args.probe_tasks.read_text(encoding="utf-8"))
    probe_tasks = [
        task for task in probe_doc["tasks"]
        if task.get("language") in {"python", "javascript"}
    ][:10]
    if not probe_tasks:
        raise ValueError("No probe tasks available")

    steps_per_epoch = math.ceil(len(train_sequences) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    run_config = {
        "cycle": "phase7-cycle4-pretrain-8k-corpus-v3",
        "dataset": "nyxo-code-corpus-v3-8k",
        "dataset_id": manifest["dataset_id"],
        "dataset_manifest_sha256": file_sha256(args.dataset_dir / "manifest.json"),
        "train_sha256": manifest["artifacts"]["train.jsonl"]["sha256"],
        "validation_sha256": manifest["artifacts"]["validation.jsonl"]["sha256"],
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
        "seed": args.seed,
        "train_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "initialisation": "random; no pretrained or historical weights",
        "eos_policy": "one EOS after a complete syntactic unit",
        "probe_tasks": [task["task_id"] for task in probe_tasks],
    }
    config_hash = _canonical_hash(run_config)
    run_id = f"phase7-cycle4-8k-{config_hash[:12]}"
    run_dir = args.runs_dir / run_id
    if run_dir.exists() and any(run_dir.glob("checkpoint_*.pt")):
        raise FileExistsError(f"Run directory already has checkpoints: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(run_dir).free
    if free_disk < MIN_FREE_DISK:
        raise RuntimeError(f"Insufficient disk space: {free_disk} bytes free")

    set_seed(args.seed)
    model = DecoderOnlyTransformer(model_config).to(device)
    parameter_count = model.parameter_count()
    if parameter_count != 6_901_760:
        raise ValueError(f"Unexpected parameter count: {parameter_count}")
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

    if args.dry_run:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        step_seconds: list[float] = []
        step_tokens: list[int] = []
        for _ in range(3):
            batch = train_sequences[: args.batch_size]
            input_ids, targets, mask = build_batch(batch, pad_token_id=pad_token_id, device=device)
            started_step = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            output = model(input_ids, targets=targets, attention_mask=mask)
            assert output.loss is not None
            output.loss.backward()
            clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()
            step_seconds.append(time.perf_counter() - started_step)
            step_tokens.append(sum(len(sequence) for sequence in batch))
        probes = {
            "no_bos": _probe(
                model, tokenizer, probe_tasks, device=device,
                context=model_config.max_sequence_length,
                max_new_tokens=32, add_bos=False,
            ),
            "bos": _probe(
                model, tokenizer, probe_tasks, device=device,
                context=model_config.max_sequence_length,
                max_new_tokens=32, add_bos=True,
            ),
        }
        mean_step = sum(step_seconds) / len(step_seconds)
        print(
            json.dumps(
                {
                    "event": "dry_run",
                    "steps": len(step_seconds),
                    "mean_step_seconds": round(mean_step, 4),
                    "tokens_per_second": round(sum(step_tokens) / sum(step_seconds), 1),
                    "estimated_seconds_per_epoch": round(mean_step * steps_per_epoch, 1),
                    "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
                    "probes": {
                        name: {
                            key: value
                            for key, value in probe.items()
                            if key != "records"
                        }
                        for name, probe in probes.items()
                    },
                }
            ),
            flush=True,
        )
        return 0

    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []
    validation_history: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    global_step = 0
    tokens_seen = 0
    best_validation = float("inf")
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
                "train_sequences": len(train_sequences),
                "validation_sequences": len(validation_sequences),
                "steps_per_epoch": steps_per_epoch,
                "total_steps": total_steps,
                "train_tokens": sum(len(sequence) for sequence in train_sequences),
                "free_disk": free_disk,
                "free_vram": free_vram,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            }
        ),
        flush=True,
    )

    def run_validation(epoch: int) -> None:
        nonlocal best_validation, no_improvement
        validation_loss = _evaluate_loss(
            model,
            validation_sequences,
            pad_token_id=pad_token_id,
            batch_size=args.batch_size,
            device=device,
        )
        probes = {
            "no_bos": _probe(
                model, tokenizer, probe_tasks, device=device,
                context=model_config.max_sequence_length,
                max_new_tokens=64, add_bos=False,
            ),
            "bos": _probe(
                model, tokenizer, probe_tasks, device=device,
                context=model_config.max_sequence_length,
                max_new_tokens=64, add_bos=True,
            ),
        }
        entry = {
            "step": global_step,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "probes": {name: {key: value for key, value in probe.items() if key != "records"} for name, probe in probes.items()},
        }
        validation_history.append(entry)
        print(
            json.dumps(
                {
                    "event": "validation",
                    "step": global_step,
                    "epoch": epoch,
                    "validation_loss": round(validation_loss, 6),
                    "no_bos_non_empty": probes["no_bos"]["non_empty_rate"],
                    "no_bos_immediate_eos": probes["no_bos"]["immediate_eos_rate"],
                    "bos_non_empty": probes["bos"]["non_empty_rate"],
                    "bos_immediate_eos": probes["bos"]["immediate_eos_rate"],
                    "no_bos_mean_tokens": probes["no_bos"]["mean_continuation_tokens"],
                }
            ),
            flush=True,
        )
        if validation_loss < best_validation - args.min_delta:
            best_validation = validation_loss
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
                    "cycle": "phase7-cycle4-pretrain-8k-corpus-v3",
                    "config_hash": config_hash,
                    "selection": "best_validation_loss",
                    "validation_loss": validation_loss,
                },
            )
            digest = _write_sidecar(path)
            checkpoints.append({"path": str(path), "sha256": digest, "step": global_step, "best": True})
            print(json.dumps({"event": "best_checkpoint", "path": str(path), "validation_loss": validation_loss}), flush=True)
        else:
            no_improvement += 1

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
                                "tokens_seen": tokens_seen,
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
                            "cycle": "phase7-cycle4-pretrain-8k-corpus-v3",
                            "config_hash": config_hash,
                            "dataset_id": manifest["dataset_id"],
                        },
                    )
                    digest = _write_sidecar(path)
                    checkpoints.append({"path": str(path), "sha256": digest, "step": global_step})
                    print(json.dumps({"event": "checkpoint", "path": str(path)}), flush=True)
                if global_step % args.validation_interval == 0:
                    run_validation(epoch + 1)
                    if no_improvement >= args.patience:
                        stop_reason = "validation_plateau"
                        break
            if stop_reason in {"max_steps", "validation_plateau"}:
                break
            if global_step % args.validation_interval != 0:
                run_validation(epoch + 1)
            if no_improvement >= args.patience:
                stop_reason = "validation_plateau"
                break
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
                "cycle": "phase7-cycle4-pretrain-8k-corpus-v3",
                "config_hash": config_hash,
                "stop_reason": stop_reason,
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
            "best_validation_loss": best_validation if math.isfinite(best_validation) else None,
            "validation_history": validation_history,
            "history": history,
            "checkpoints": checkpoints,
            "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "elapsed_seconds": elapsed,
            "disk_free_before": free_disk,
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
