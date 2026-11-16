# NYXO-CODE Scaling Storage Budget

## Current measured storage

- Volume total: `536,055,115,776` bytes.
- Free at Phase 5 measurement: `53,567,524,864` bytes.
- Raw Phase 4 fixture: 4,771 bytes.
- Processed Phase 4 artifacts: 14,504 bytes.
- Phase 3 reference checkpoint: 1,993,357 bytes.

## Per-model estimates

The table assumes the 32K vocabulary / 2,048 context planning configurations,
FP16/BF16 weights, and one full Adam-style training state at 16 bytes/parameter.
It excludes data, logs, temporary files, activation spill, and multiple retained
checkpoints.

The 16-byte training-state estimate is a planning decomposition of parameter
weights, gradients, and Adam moments/master values. Exact storage depends on the
precision policy and optimizer implementation and must be measured in the first
approved pilot.

| Candidate | FP16/BF16 weights | One training-state estimate | Suggested retained checkpoints | Approx. checkpoint budget |
| ---: | ---: | ---: | ---: | ---: |
| 10M | 21.0 MB | 193 MB | 2 | 386 MB |
| 50M | 86.1 MB | 890 MB | 2 | 1.78 GB |
| 100M | 187.1 MB | 2.10 GB | 2 | 4.20 GB |
| 300M | 564.0 MB | 5.87 GB | 2 | 11.74 GB |
| 500M | 988.7 MB | 10.02 GB | 2 | 20.04 GB |

The current free volume is insufficient for a comfortable 500M two-checkpoint
run once data, framework, logs, and temporary copies are included. The Phase 3
PyTorch environment already occupies multiple gigabytes. The 1B estimated
training state is approximately 18.85 GB before overhead and is not a current
single-volume/single-GPU target.

## Retention policy

Keep the latest valid checkpoint and one previous recovery checkpoint. Use atomic
writes and sidecar hashes. Never delete the only valid checkpoint, the Phase 3
reference checkpoint, or user data automatically. Raw and processed data remain
outside normal source control.
