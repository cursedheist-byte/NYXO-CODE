# NYXO-CODE Phase 5A Model Design

**Experiment:** `phase5a-5m-technical-pilot-v0.1`  
**Architecture:** decoder-only causal Transformer  
**Initialization:** independent random initialization  
**Status:** Technical pilot complete; no 10M training started

## Configuration

| Setting | Value |
| --- | ---: |
| Layers | 6 |
| Attention heads | 4 |
| Hidden dimension | 256 |
| Feed-forward dimension | 1,024 |
| Context length | 256 |
| Vocabulary | 512 validation-artifact tokens |
| Normalization | Pre-norm LayerNorm |
| Activation | GELU |
| Attention | Explicit manual causal self-attention |
| Position mechanism | Learned positional embeddings |
| Weight tying | Enabled |
| Bias | Enabled |
| Dropout | 0.1 |
| Precision | FP32 |
| Seed | 5050 |
| Trainable parameters | 4,935,680 |

The configuration is stored in `configs/model/phase5a_5m.json`. It is a new
model identity and does not alter `configs/model/phase3_reference.json` or the
Phase 3 checkpoint.

## Why this design

Six layers and 256 hidden dimensions provide a useful technical step above the
495K reference while remaining small enough for a short CUDA measurement. The
512-token artifact is retained because production vocabulary selection remains
undecided; its use here is explicitly validation-only.

The Phase 3 implementation remains the reference architecture. RoPE, RMSNorm,
SwiGLU, fused/efficient attention, and mixed precision were evaluated as future
isolated experiments but were not combined into Phase 5A. This keeps checkpoint
compatibility and attribution clear.

## Data boundary

The pilot used only the approved original Phase 4 synthetic fixture and its
manifest/split. It does not establish coding, multilingual, instruction,
reasoning, or generalization capability.
