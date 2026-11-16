# NYXO-CODE Phase 4 Training Telemetry

**Implementation:** `src/training/telemetry.py`

## Machine-readable records

`metrics.jsonl` records step-level:

- epoch and update step,
- training and optional validation loss,
- learning rate and batch size,
- cumulative token count and tokens/second,
- elapsed time,
- CUDA availability and GPU name,
- allocated and peak CUDA memory when PyTorch exposes it,
- available RAM on Windows when the OS API is available, and
- CPU load when the platform exposes a load measurement.

`events.jsonl` records validation, checkpoint-save, run-finished, and error
events. Terminal progress is concise and can be disabled in configuration.

The telemetry path does not depend on `nvidia-smi`; unavailable measurements are
stored as `null`. This preserves the known environment behavior where
`nvidia-smi` reports an NVML initialization error while PyTorch CUDA works.

## Storage reporting

`src/training/storage.py` measures raw, processed, checkpoint, and cache sizes,
estimates processed size before a run, and reports free bytes on relevant
volumes. It never deletes user data or temporary artifacts automatically.
