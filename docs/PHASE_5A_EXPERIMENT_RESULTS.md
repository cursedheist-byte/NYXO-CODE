# NYXO-CODE Phase 5A Experiment Results

**Experiment ID:** `phase5a-5m-technical-pilot-v0.1`

## Experiment 1 — initialization and numerical path

PASS. The resolved model contains **4,935,680** independently initialized,
trainable parameters. Forward and backward passes completed on CUDA with finite
logits, loss, and gradients. The model uses the existing tokenizer vocabulary
without changing special-token IDs.

## Experiment 2 — technical smoke training

PASS. One epoch completed with six optimizer updates and 402 processed tokens.

| Metric | Result |
| --- | ---: |
| Initial loss | 6.24499 |
| Final training loss | 6.06523 |
| Final validation loss | 6.10836 |
| Duration | 8.0455 s |
| Final checkpoint | 59,336,795 bytes |
| Peak allocated VRAM | 116,938,752 bytes |
| Peak reserved VRAM | 123,731,968 bytes |
| Generation smoke output | `def add(a, b):\\n    eeeeeeee` |

The output and losses verify mechanics only. They are not coding-intelligence
evidence.

## Experiment 3 — recovery and reproducibility

PASS. The run interrupted after update 2, resumed from the valid checkpoint,
and completed at update 6. The uninterrupted smoke checkpoint and resumed final
checkpoint had identical model state tensors. Compatibility metadata and
checkpoint sidecar integrity also passed.

## Baseline comparison

The identical approved validation split and tokenizer produced:

| Model | Parameters | Validation loss | Generation latency |
| --- | ---: | ---: | ---: |
| Phase 3 reference | 495,104 | 6.28165 | 0.0891 s |
| Phase 5A pilot | 4,935,680 | 6.10836 | 0.0929 s |

This small difference is a technical comparison on synthetic data only. It does
not demonstrate superior coding ability or intelligence.
