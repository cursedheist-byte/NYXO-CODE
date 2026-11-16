# NYXO-CODE Scaling Compute Budget

## Measured baseline

The current CUDA probe measured a 495,104-parameter FP32 model with a two-sample,
52-token batch:

- one training step: `0.7227 s`;
- measured input throughput: approximately `72 tokens/s` for this tiny probe;
- peak allocated memory: `28.2 MB`;
- free GPU memory after step: `11.38 GB`.

These values are not scalable throughput estimates. Small kernels, short
sequences, and the reference model underutilize the device.

At the measured baseline rate, processing one billion tokens would take roughly
160.8 continuous days. This is an arithmetic extrapolation from the tiny probe,
not a candidate-model duration forecast. For planning sensitivity only, one
billion tokens would take approximately 11.6 days at 1,000 tokens/s, 27.8 hours
at 10,000 tokens/s, or 2.8 hours at 100,000 tokens/s. Candidate-specific
throughput must be measured before using any duration for a budget decision.

## Analytical compute model

For planning only, use approximately `6 × parameter_count` training FLOPs per
token for a dense causal Transformer. The measurement record includes the
corresponding per-token and one-billion-token estimates for each candidate.
Actual cost depends on sequence length, batch size, precision, attention kernel,
gradient accumulation, optimizer, and utilization.

| Candidate | Planning parameters | Approx. FLOPs/token | Approx. FLOPs for 1B tokens | Compute decision |
| ---: | ---: | ---: | ---: | --- |
| 5M | 4.85M | 29.1M | 2.91e16 | first technical pilot |
| 10M | 10.49M | 63.0M | 6.30e16 | first quality pilot |
| 50M | 43.06M | 258.4M | 2.58e17 | later, measured gate |
| 100M | 93.53M | 561.2M | 5.61e17 | conditional |
| 300M | 282.01M | 1.69B | 1.69e18 | not current target |
| 500M | 494.35M | 2.97B | 2.97e18 | not current target |

No wall-clock duration is claimed for these candidates. A duration estimate
requires a measured candidate-specific tokens/second benchmark, which Phase 5
does not run automatically under the current approval gate.

## Budget policy

- Use CPU for correctness tests and short data checks.
- Measure GPU throughput and peak memory before committing to a pilot.
- Save recovery checkpoints at a frequency compatible with the cloud session.
- Do not spend, rent, upload, or extend compute without explicit approval.
- Stop a run if memory, storage, or daily compute assumptions are exceeded.
