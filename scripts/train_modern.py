"""Train the modern NYXO-CODE decoder-only model.

This is the Phase-8 entry point. It differs from the Phase-7 trainer
(``scripts/train_python_specialization.py``) in the ways that matter for
scale:

* bf16 autocast, gradient accumulation and gradient checkpointing are on by
  default, which is what allows a 132M–274M model to train on a 12 GB card;
* batches are formed by a **token budget** rather than a fixed record
  count, so padding waste does not scale with the batch;
* checkpoints store bf16 weights with a separate optimiser file, so a run
  can be resumed without keeping every historical snapshot on disk;
* validation loss is recorded but never used to promote a checkpoint —
  promotion is a functional decision made by the evaluation suite.

Examples::

    .venv/Scripts/python.exe scripts/train_modern.py \\
        --config configs/model/modern_132m_ctx1024.json \\
        --dataset-dir studio/workspace/datasets/nyxo-code-multilang-corpus-v1 \\
        --tokenizer configs/tokenizer/phase8_byte_level_bpe_32k_v1 \\
        --steps 4000 --run-id phase8-multilang-132m-pretrain
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.model.modern import (  # noqa: E402
    ModernDecoderOnlyTransformer,
    ModernModelConfig,
    load_modern_checkpoint,
    swiglu_hidden_dim,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.modern.data import TokenBudgetBatcher, build_record_stores  # noqa: E402
from src.training.modern.lock import RunLock  # noqa: E402
from src.training.modern.trainer import ModernTrainer, TrainingConfig  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="model configuration JSON")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "studio/workspace/runs")
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--max-tokens-per-batch", type=int, default=32768)
    parser.add_argument("--max-records-per-batch", type=int, default=512)
    parser.add_argument(
        "--bucket-tokens",
        type=int,
        default=64,
        help="length-bucket width for batching; smaller means less padding waste",
    )
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument(
        "--prefetch",
        type=int,
        default=4,
        help="batches to collate ahead on a worker thread; 0 disables",
    )
    parser.add_argument(
        "--compile",
        dest="compile_model",
        action="store_true",
        help="wrap the model in torch.compile (pays a long first-step cost)",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adamw", "adafactor"),
        default="adamw",
        help="adamw keeps 8 bytes of state per parameter; adafactor keeps ~0",
    )
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    parser.add_argument("--validation-interval", type=int, default=500)
    parser.add_argument("--checkpoint-interval", type=int, default=1000)
    parser.add_argument(
        "--keep-last-checkpoints",
        type=int,
        default=3,
        help="how many intermediate checkpoint_step_* groups to keep on disk",
    )
    parser.add_argument("--patience", type=int, default=2000)
    parser.add_argument("--max-sequence-length", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--init-from", type=Path, default=None, help="initialise weights from a checkpoint")
    parser.add_argument("--resume", type=Path, default=None, help="resume weights, optimiser and step counter")
    parser.add_argument("--dry-run", action="store_true", help="measure throughput and exit")
    parser.add_argument("--dry-run-warmup", type=int, default=5, help="warm-up steps excluded from the measurement")
    parser.add_argument(
        "--use-padding-mask",
        action="store_true",
        help="pass an explicit padding mask (exact but much slower; off by default)",
    )
    parser.add_argument("--min-free-disk", type=int, default=5_000_000_000)
    parser.add_argument(
        "--token-cache-dir",
        type=Path,
        default=None,
        help="directory for the packed token cache (default: <dataset-dir>/../token_cache)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    config = ModernModelConfig.load(args.config)
    if config.vocab_size is None:
        config = config.resolve(tokenizer.vocab_size)

    max_length = args.max_sequence_length or config.max_sequence_length
    cache_dir = args.token_cache_dir or (args.dataset_dir.parent / "token_cache")
    stores = build_record_stores(
        args.dataset_dir, tokenizer, max_length=max_length, cache_dir=cache_dir
    )
    train_store = stores["train"]
    validation_store = stores.get("validation")

    model = ModernDecoderOnlyTransformer(config, use_checkpoint=not args.no_gradient_checkpointing)

    if args.init_from is not None:
        load_modern_checkpoint(args.init_from, model, map_location="cpu")

    run_dir = args.output_root / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # One trainer per run directory. The supervisor's lock protects the
    # supervisor, but a trainer can also be started directly, and two
    # trainers writing the same run directory corrupt it: duplicate steps
    # in the log, two writers fighting over the checkpoints, and twice the
    # memory on the card.
    run_lock = RunLock(run_dir / "trainer.lock")
    if not run_lock.acquire():
        print(
            f"another trainer is already writing to {run_dir} (pid {run_lock.owner()})",
            flush=True,
        )
        return 1
    # Release the lock on every exit path, including an exception.
    atexit.register(run_lock.release)

    training_config = TrainingConfig(
        run_id=args.run_id,
        output_dir=str(run_dir),
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        total_steps=args.steps,
        max_tokens_per_batch=args.max_tokens_per_batch,
        max_records_per_batch=args.max_records_per_batch,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_grad_norm=args.max_grad_norm,
        weight_decay=args.weight_decay,
        precision=args.precision,
        optimizer=args.optimizer,
        compile_model=args.compile_model,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        use_padding_mask=args.use_padding_mask,
        validation_interval=args.validation_interval,
        checkpoint_interval=args.checkpoint_interval,
        keep_last_checkpoints=args.keep_last_checkpoints,
        patience=args.patience,
        min_free_disk=args.min_free_disk,
        seed=args.seed,
        device=args.device,
    )

    trainer = ModernTrainer(training_config, model, train_store, validation_store)
    if args.resume is not None:
        trainer.load_checkpoint(args.resume)

    run_metadata = {
        "run_id": args.run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_config": config.to_dict(),
        "parameters": model.parameter_count(),
        "tokenizer": str(args.tokenizer),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "dataset_dir": str(args.dataset_dir),
        "train_records": len(train_store),
        "validation_records": len(validation_store) if validation_store else 0,
        "training_config": training_config.to_dict(),
        "init_from": str(args.init_from) if args.init_from else None,
        "resume": str(args.resume) if args.resume else None,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(run_metadata, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )

    def batches(store, max_tokens: int, max_records: int, bucket_tokens: int, epoch: int = 0, start: int = 0):
        # The packed corpus is handed to the batcher directly: materialising
        # 500k+ records as Python lists would cost several gigabytes of RAM.
        batcher = TokenBudgetBatcher(
            store.corpus,
            max_tokens=max_tokens,
            max_records=max_records,
            bucket_tokens=bucket_tokens,
            seed=args.seed,
        )
        def pending():
            for index, batch in enumerate(batcher.epoch_batches(epoch)):
                if index < start:
                    # Already consumed before the run was interrupted. Skipping
                    # here, before the collate, saves about 50 ms per skipped
                    # batch - this machine is powered off by the hypervisor
                    # without warning, so the run is resumed often, and eight
                    # minutes of pure overhead by step 10,000 is a lot of
                    # training time to lose.
                    continue
                yield batch

        # The trainer's unit of work is a *list* of micro-batches, so that
        # gradient accumulation can split one optimiser step over several
        # forward passes. One collated batch is one micro-batch.
        #
        # Collation is pure CPU work (gather records, pad, build tensors) and
        # was previously done between steps, leaving the GPU idle. Measured
        # end-to-end throughput was 21-37% below the in-step figure for that
        # reason. Preparing the next batches on a worker thread overlaps that
        # work with the current step's kernels. Device copies stay on the
        # main thread so that all CUDA work remains on one stream.
        if args.prefetch <= 0:
            for batch in pending():
                yield [batcher.collate(batch, trainer.device)]
            return

        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        queue: deque = deque()
        with ThreadPoolExecutor(max_workers=1) as pool:
            def submit_next() -> bool:
                batch = next(source, None)
                if batch is None:
                    return False
                queue.append(pool.submit(batcher.collate, batch, "cpu"))
                return True

            source = pending()
            for _ in range(args.prefetch):
                if not submit_next():
                    break
            while queue:
                prepared = queue.popleft().result()
                submit_next()
                yield [tuple(tensor.to(trainer.device, non_blocking=True) for tensor in prepared)]

    if args.dry_run:
        started = time.perf_counter()
        steps = 0
        measured = []
        for batch in batches(train_store, args.max_tokens_per_batch, args.max_records_per_batch, args.bucket_tokens):
            stats = trainer.train_step(batch)
            steps += 1
            if steps > args.dry_run_warmup:
                measured.append(stats)
            if steps >= args.dry_run_warmup + 5:
                break
        elapsed = time.perf_counter() - started
        tokens = sum(m["tokens"] for m in measured)
        seconds = sum(m["seconds"] for m in measured)
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "parameters": model.parameter_count(),
                    "steps_measured": len(measured),
                    "warmup_steps": args.dry_run_warmup,
                    "wall_seconds": round(elapsed, 2),
                    "tokens_per_second": round(tokens / seconds, 1) if seconds else 0.0,
                    "mean_step_seconds": round(seconds / len(measured), 4) if measured else 0.0,
                    "tokens_per_batch": measured[0]["tokens"] if measured else 0,
                    "train_loss": round(measured[-1]["loss"], 6) if measured else 0.0,
                    "peak_allocated_mb": (
                        round(torch.cuda.max_memory_allocated(trainer.device) / 1024**2, 1)
                        if trainer.device.type == "cuda"
                        else 0
                    ),
                },
                indent=2,
            )
        )
        return 0

    summary = trainer.train(
        # Factories, not generators: a generator is exhausted after one
        # pass, so a multi-epoch run would spin on empty epochs and every
        # validation after the first would measure nothing. The epoch index
        # is passed in so that each epoch sees a different data order and a
        # resumed run continues where it stopped. The resume cursor is
        # passed in as well, so the consumed batches are skipped before
        # they are collated - see ``batches`` above.
        lambda epoch, start=0: batches(
            train_store, args.max_tokens_per_batch, args.max_records_per_batch, args.bucket_tokens, epoch, start
        ),
        (
            lambda epoch: batches(
                validation_store, args.max_tokens_per_batch, args.max_records_per_batch, args.bucket_tokens, epoch
            )
            if validation_store
            else None
        ),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
