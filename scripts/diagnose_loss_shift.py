"""Measure the difference between copy targets and next-token targets.

This script exists because of a bug that was invisible in the loss curve.

The modern trainer used to build its targets as a copy of the input token
ids::

    targets = record_ids              # position t predicts the token at t

Position ``t`` was therefore asked to predict the token it had just been
given. Because the model config ties the LM head to the token embedding
(``tie_embeddings: true``) and scales the embedding by ``sqrt(dim)``
(``scale_embeddings: true``), the logit of the *input* token is

    ||emb(x)||^2 * embedding_dim  ~=  0.307 * 768  ~=  236

at initialisation. The copy task is essentially solved before training
starts, so the training loss collapsed to ~1e-4 within a couple of hundred
steps and looked perfectly healthy. The model was learning to echo its input,
not to model language.

The correct convention is the standard one: position ``t`` predicts the
token at ``t + 1``.

This script measures both conventions on the real corpus with a small model
and writes the result as JSON. It is the evidence behind the fix, and it
doubles as a standing check that the training signal is a language-modelling
signal: a real LM loss starts near ``ln(vocab_size)`` and decreases slowly;
a copy loss starts near zero.

Usage::

    .venv/Scripts/python.exe scripts/diagnose_loss_shift.py \\
        --dataset-dir studio/workspace/datasets/nyxo-code-multilang-corpus-v1 \\
        --tokenizer configs/tokenizer/phase8_byte_level_bpe_32k_v1 \\
        --output docs/evaluation/loss_shift_diagnosis.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.model.modern import ModernDecoderOnlyTransformer, ModernModelConfig  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.modern.data import (  # noqa: E402
    IGNORE_INDEX,
    PAD,
    TokenBudgetBatcher,
    build_record_stores,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--token-cache-dir",
        type=Path,
        default=None,
        help="directory for the packed token cache (default: <dataset-dir>/../token_cache)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-tokens-per-batch", type=int, default=8192)
    parser.add_argument("--max-records-per-batch", type=int, default=64)
    parser.add_argument("--bucket-tokens", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-kv-heads", type=int, default=2)
    parser.add_argument("--max-sequence-length", type=int, default=512)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def small_config(vocab_size: int, args: argparse.Namespace) -> ModernModelConfig:
    """A small model with the same structural choices as the real one.

    The structural choices that matter for this experiment are the tied
    embedding and the embedding scale, because those are what make the copy
    task trivially solvable. Both are kept.
    """

    return ModernModelConfig(
        embedding_dim=args.embedding_dim,
        ffn_hidden_dim=args.embedding_dim * 2,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        max_sequence_length=args.max_sequence_length,
        vocab_size=vocab_size,
        tie_embeddings=True,
        scale_embeddings=True,
        loss_chunk_recompute=True,
        loss_chunk_tokens=4096,
    )


def build_batch(
    corpus,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the padded input ids, the prompt lengths and the prompt flags.

    This mirrors the first half of ``TokenBudgetBatcher.collate`` so that
    both target conventions can be derived from the same inputs.
    """

    lengths = corpus.lengths()[indices]
    max_len = int(lengths.max())

    input_ids = np.full((indices.shape[0], max_len), PAD, dtype=np.int64)
    for row, index in enumerate(indices):
        start = int(corpus.offsets[index])
        end = int(corpus.offsets[index + 1])
        length = end - start
        input_ids[row, :length] = corpus.tokens[start:end]

    prompt_lengths = corpus.prompt_lengths[indices]
    loss_on_prompt = corpus.loss_on_prompt[indices]
    return input_ids, prompt_lengths, loss_on_prompt


def copy_targets(
    input_ids: np.ndarray, prompt_lengths: np.ndarray, loss_on_prompt: np.ndarray
) -> np.ndarray:
    """The broken convention: position t predicts the token at t."""

    targets = input_ids.astype(np.int64)
    positions = np.arange(targets.shape[1])[None, :]
    ignore = (~loss_on_prompt[:, None]) & (positions < prompt_lengths[:, None])
    targets[ignore] = IGNORE_INDEX
    targets[targets == PAD] = IGNORE_INDEX
    return targets


def next_token_targets(
    input_ids: np.ndarray, prompt_lengths: np.ndarray, loss_on_prompt: np.ndarray
) -> np.ndarray:
    """The correct convention: position t predicts the token at t+1."""

    targets = np.full(input_ids.shape, IGNORE_INDEX, dtype=np.int64)
    targets[:, :-1] = input_ids[:, 1:]
    positions = np.arange(targets.shape[1])[None, :]
    ignore = (~loss_on_prompt[:, None]) & ((positions + 1) < prompt_lengths[:, None])
    targets[ignore] = IGNORE_INDEX
    targets[targets == PAD] = IGNORE_INDEX
    return targets


def run_convention(
    name: str,
    config: ModernModelConfig,
    batches: list[np.ndarray],
    corpus,
    device: torch.device,
    args: argparse.Namespace,
) -> dict:
    """Train a fresh model for a fixed number of steps under one convention."""

    torch.manual_seed(20240101)
    model = ModernDecoderOnlyTransformer(config, use_checkpoint=False).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)

    curve: list[dict] = []
    initial_loss: float | None = None
    step = 0
    for indices in batches:
        input_ids, prompt_lengths, loss_on_prompt = build_batch(corpus, indices)
        if name == "legacy_copy":
            targets = copy_targets(input_ids, prompt_lengths, loss_on_prompt)
        else:
            targets = next_token_targets(input_ids, prompt_lengths, loss_on_prompt)

        input_tensor = torch.from_numpy(input_ids).to(device=device, dtype=torch.long)
        target_tensor = torch.from_numpy(targets).to(device=device, dtype=torch.long)

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            output = model(input_tensor, targets=target_tensor)
        loss = output.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        value = float(loss.detach())
        if initial_loss is None:
            initial_loss = value
        step += 1
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            curve.append({"step": step, "loss": round(value, 8)})
        if step >= args.steps:
            break

    return {
        "convention": name,
        "initial_loss": None if initial_loss is None else round(initial_loss, 8),
        "final_loss": curve[-1]["loss"] if curve else None,
        "min_loss": min(point["loss"] for point in curve) if curve else None,
        "curve": curve,
    }


def main() -> int:
    args = parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    config = small_config(tokenizer.vocab_size, args)
    cache_dir = args.token_cache_dir or (args.dataset_dir.parent / "token_cache")
    stores = build_record_stores(
        args.dataset_dir,
        tokenizer,
        max_length=args.max_sequence_length,
        cache_dir=cache_dir,
    )
    train_store = stores["train"]
    corpus = train_store.corpus

    batcher = TokenBudgetBatcher(
        corpus,
        max_tokens=args.max_tokens_per_batch,
        max_records=args.max_records_per_batch,
        bucket_tokens=args.bucket_tokens,
        seed=1337,
    )
    batches = list(batcher.epoch_batches())[: max(1, args.steps)]

    device = torch.device(args.device)

    results = []
    for convention in ("legacy_copy", "next_token"):
        results.append(
            run_convention(convention, config, batches, corpus, device, args)
        )
        print(f"{convention}: {results[-1]['curve']}", flush=True)

    legacy = results[0]
    fixed = results[1]
    uniform_loss = math.log(tokenizer.vocab_size)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "purpose": (
            "Show that the modern trainer's missing next-token shift turned the "
            "language-modelling objective into a copy task whose loss collapses "
            "at initialisation."
        ),
        "model": {
            "embedding_dim": args.embedding_dim,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "num_kv_heads": args.num_kv_heads,
            "max_sequence_length": args.max_sequence_length,
            "tie_embeddings": True,
            "scale_embeddings": True,
            "vocab_size": tokenizer.vocab_size,
            "parameters": ModernDecoderOnlyTransformer(config).parameter_count(),
        },
        "data": {
            "dataset_dir": str(args.dataset_dir),
            "train_records": len(train_store),
            "steps": args.steps,
            "batches_used": len(batches),
            "supervised_fraction": round(
                float(np.mean(corpus.loss_on_prompt)), 6
            ),
        },
        "uniform_baseline_loss": round(uniform_loss, 6),
        "conventions": results,
        "conclusion": {
            "legacy_copy_initial_loss": legacy["initial_loss"],
            "legacy_copy_final_loss": legacy["final_loss"],
            "next_token_initial_loss": fixed["initial_loss"],
            "next_token_final_loss": fixed["final_loss"],
            "copy_initial_loss_relative_to_uniform": round(
                legacy["initial_loss"] / uniform_loss, 6
            ),
            "next_token_initial_loss_relative_to_uniform": round(
                fixed["initial_loss"] / uniform_loss, 6
            ),
            # A correctly aligned next-token objective must start at the
            # uniform-prediction loss: the model knows nothing about the
            # corpus at initialisation, so ln(vocab_size) is the only
            # defensible starting point.
            "copy_loss_is_degenerate": (
                legacy["initial_loss"] < 0.75 * uniform_loss
                and legacy["final_loss"] < 1.0
            ),
            "next_token_loss_is_language_modelling": (
                abs(fixed["initial_loss"] - uniform_loss) / uniform_loss < 0.05
                and fixed["final_loss"] < fixed["initial_loss"]
            ),
            "note": (
                "A copy loss that starts far below ln(vocab_size) means the "
                "model was partly echoing its input before training began. "
                "A next-token loss that starts at ln(vocab_size) and decreases "
                "slowly is the expected language-modelling behaviour."
            ),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["conclusion"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
