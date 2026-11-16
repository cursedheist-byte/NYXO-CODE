# NYXO-CODE Architecture Scaling Analysis

Phase 5 evaluates alternatives without replacing the Phase 3 reference model.

| Candidate | Coding value | Complexity | Memory/compute effect | Compatibility | Recommendation |
| --- | --- | --- | --- | --- | --- |
| RoPE | Better relative position behavior and context extension than learned absolute positions | moderate; requires position-aware attention changes | removes learned position table, adds rotary operations | checkpoint-incompatible; needs new architecture/version | test at 10M after baseline |
| RMSNorm | lower parameter/operation overhead and common stable deep-model pattern | low/moderate | slightly lower memory and normalization cost | checkpoint-incompatible | strong later candidate |
| SwiGLU/gated FFN | greater nonlinear capacity for code transformations | moderate | more FFN parameters and activation cost | checkpoint-incompatible | compare only with matched parameter budget |
| fused/SDPA attention | throughput and memory improvement | moderate; backend/device behavior must be verified | potentially lower activation memory | weights compatible if numerically equivalent | optimize after correctness baseline |
| mixed precision | materially lower memory and higher throughput on supported GPU | moderate; requires loss scaling/numerical checks | lower weights/activations; optimizer policy remains | checkpoint metadata must record dtype/scaler | measure at 5M first |
| tied embeddings | reduces vocabulary/output parameter duplication | already implemented | saves `vocab × hidden` weights | current checkpoints rely on it | retain for first pilots |
| improved initialization | can improve stability at depth/scale | low once selected | negligible memory effect | requires new versioned experiment | test with loss/gradient diagnostics |
| context extension | supports repository and multi-file examples | high memory/compute impact with attention | quadratic attention cost and larger positions/KV cache | new config/checkpoint | defer until corpus/context evidence |

## Recommendation

Keep the Phase 3 dense architecture as the correctness reference. The first
architecture experiment should be a matched-parameter comparison of learned
positions versus RoPE and LayerNorm versus RMSNorm at 5M–10M. Do not combine
RoPE, RMSNorm, SwiGLU, fused attention, mixed precision, and context extension
in one change; attribution would be lost.

## Compatibility rule

Any architecture change requires a new model architecture identifier, config,
checkpoint compatibility rule, parameter count, numerical tests, and a matched
evaluation record. The Phase 3 checkpoint remains loadable only by its existing
configuration.
