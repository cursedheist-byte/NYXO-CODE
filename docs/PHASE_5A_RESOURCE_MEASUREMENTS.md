# NYXO-CODE Phase 5A Resource Measurements

All values below are measured unless marked as an estimate. Full machine-readable
results: `configs/model/phase5a_pilot_results.json`.

## Environment

| Resource | Measurement |
| --- | ---: |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| CUDA runtime | 12.8 |
| GPU | NVIDIA RTX 5070, capability 12.0 |
| GPU total memory | 12,820,480,000 bytes |
| GPU free at final report | 11,247,026,176 bytes |
| Guest RAM total | 25,727,832,064 bytes |
| RAM available during pilot | 13,127,856,128 bytes |
| Disk free after pilot | 52,084,191,232 bytes |

## Forward/backward measurement

Measured with a two-sample train batch and 66 input tokens:

- initialization: `0.5717 s`;
- forward/loss: `0.5306 s`;
- backward plus optimizer step: `0.7486 s`;
- peak allocated VRAM: `116,938,752 bytes`;
- peak reserved VRAM: `123,731,968 bytes`;
- finite gradients: true;
- gradient tensors: 76.

## Storage

- Final smoke checkpoint: `59,336,795 bytes`.
- Phase 3 reference checkpoint was preserved and not written.
- Pilot checkpoints are under ignored `runs/phase5a_5m/` directories.

These results are short-run measurements and do not forecast 5M throughput for
long sequences or production data.
