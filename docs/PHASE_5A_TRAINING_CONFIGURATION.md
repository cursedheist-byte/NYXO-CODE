# NYXO-CODE Phase 5A Training Configuration

## Technical smoke settings

| Setting | Value |
| --- | ---: |
| Epochs | 1 |
| Batch size | 2 |
| Gradient accumulation | 1 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Scheduler | Linear |
| Warmup | 0 steps |
| Sequence limit | 256 tokens |
| Precision | FP32 |
| Device | CUDA |
| Checkpoint interval | Every optimizer step |
| Checkpoint retention | 10 recent files in each pilot run directory |
| Dataset | 16-record original synthetic fixture |
| Seed | 5050 |

The six-update smoke run processed 402 tokens. The configuration is intentionally
conservative and validates training mechanics only.

## Recovery settings

The recovery run used the same configuration, interrupted after two updates,
then resumed from `checkpoint_step_00000002.pt`. It restored model, optimizer,
scheduler, RNG, cursor, manifest, split, tokenizer, and configuration metadata.

## Deliberate omissions

No mixed precision, activation checkpointing, distributed training, larger
context, 10M model, or long-running training was started. These require separate
measurement and approval.
