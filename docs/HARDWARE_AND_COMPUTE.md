# Hardware and Compute Plan

**Document status:** Phase 0 inventory and feasibility record  
**Last checked:** 2026-11-02  
**Confidence rule:** an item is marked verified only when directly observed in the project environment

## 1. Planning inputs

The project owner supplied the following planning inputs:

| Resource | Status | Notes |
| --- | --- | --- |
| Cloud GPU model | Owner-reported: NVIDIA RTX 5070 | Not independently verified in this environment |
| GPU availability | Owner-reported: approximately 5 hours/day | Actual schedule, interruption behavior, and persistence are unknown |
| Project location | Known | `C:\Users\Antplay\NYXO-CODE` |

The owner-reported GPU is treated as a planning hypothesis, not a measured
training capability.

## 2. Environment observations

The following observations were made without installing dependencies or
starting model work:

| Item | Observation | Status |
| --- | --- | --- |
| Python | Python 3.14.7 | Observed in the current shell environment |
| CPU view | 14 logical processors reported by `nproc` | Observed in the current shell environment; host topology not fully verified |
| Memory view | `MemTotal: 25124836 kB`, approximately 24.0 GiB | Environment-reported; physical/cloud allocation still needs OS-level confirmation |
| Shell/OS view | `MINGW64_NT-10.0-19045`, x86_64 | Observed shell compatibility view; deployment OS details need confirmation |
| GPU query | `nvidia-smi` failed with `Failed to initialize NVML: Unknown Error` | GPU is not verified |
| GPU name | Not available | UNKNOWN |
| GPU VRAM | Not available | UNKNOWN |
| NVIDIA driver | Not available | UNKNOWN |
| CUDA runtime/toolkit | Not available | UNKNOWN |
| PyTorch/CUDA availability | Not checked by importing an uninstalled framework | UNKNOWN |
| Storage capacity and throughput | Not measured | UNKNOWN |
| Cloud persistence and preemption behavior | Not supplied | UNKNOWN |

The NVML failure is recorded as an observation, not interpreted as evidence
that the machine has no GPU. The exact GPU, VRAM, driver, and CUDA versions
must be verified before selecting a training configuration.

## 3. Required Phase 1 hardware report

The first implementation phase must produce a versioned machine-readable and
human-readable report containing:

- Operating system and kernel/build.
- Python version and environment path.
- CPU model, physical cores, logical processors, and instruction-set support.
- Total and available host memory.
- Storage devices, free space, and measured sequential/read-write behavior.
- GPU model, count, VRAM, compute capability, driver, and persistence mode.
- CUDA driver/runtime/toolkit versions.
- PyTorch version, build CUDA version, and a successful device enumeration.
- Precision support relevant to the verified GPU.
- Cloud session limits, interruption behavior, and checkpoint persistence.
- Network and object-storage limits if remote data is later approved.

The report must fail loudly or mark fields UNKNOWN rather than fabricate a
value. The report itself must not download datasets or weights.

## 4. Training feasibility principles

The known daily window is too limited to assume competitive from-scratch
training of a 2B–3B model. Feasibility depends on token count, sequence length,
batch size, optimizer, precision, activation memory, checkpoint frequency,
data-loading speed, interruptions, and the target quality level.

Planning approximations, useful only for memory discussion, are:

- 2B parameters at 16 bits require roughly 4 GB for raw weights.
- 3B parameters at 16 bits require roughly 6 GB for raw weights.
- Training also needs gradients, optimizer state, activations, temporary
  workspaces, framework overhead, and often one or more checkpoint copies.
- Quantization can reduce inference memory, but it does not automatically make
  full-quality from-scratch training feasible.

These are arithmetic estimates, not a training forecast. The actual verified
VRAM and benchmarked throughput are required before any scale claim.

## 5. Memory-aware design requirements

Future training infrastructure should support, where verified and justified:

- Mixed precision with numerical safety checks.
- Gradient accumulation and configurable micro-batches.
- Memory-aware sequence lengths and packing.
- Activation checkpointing when the quality/throughput tradeoff is measured.
- Streaming or sharded data loading.
- Periodic portable checkpoints.
- Recovery after preemption or session expiration.
- Explicit peak-memory telemetry.
- CPU/offload strategies only when their transfer cost is measured.

Future inference should separately measure weights, KV cache, activations,
batching overhead, context length, and image-conditioning memory.

## 6. Progressive compute strategy

1. Use CPU or the smallest verified device for unit tests and numerical checks.
2. Use tiny models for end-to-end pipeline validation.
3. Measure tokens/second and peak memory on the verified cloud GPU.
4. Select small/intermediate experiments that fit the daily window and can
   resume reliably.
5. Reassess the 2B–3B ambition using measured loss and coding quality per unit
   of compute.
6. Consider external GPU rental or multi-GPU training only after an explicit
   owner decision backed by a compute and cost estimate.

No infrastructure purchase or rental is authorized by this document.

## 7. Risks and mitigations

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| GPU is unavailable or has less VRAM than expected | Planned model does not fit | Verify device before implementation; begin with tiny configurations |
| Python 3.14/framework wheel mismatch | Environment cannot install or run | Choose a supported environment after compatibility testing |
| Five-hour sessions interrupt training | Lost progress and biased experiments | Frequent resumable checkpoints and run metadata |
| Storage is insufficient for shards/checkpoints | Runs fail or artifacts are deleted | Measure capacity before data acquisition; enforce artifact quotas |
| Data loading is slower than GPU compute | Low utilization and wasted cloud time | Benchmark loaders and use approved streaming/sharding |
| Daily budget is too small for target scale | Quality or schedule is infeasible | Use progressive scaling and document a smaller target |

## 8. Approval questions

The owner must approve any decision that:

- Commits to a minimum model scale.
- Requires rented or additional hardware.
- Changes the daily compute budget.
- Uses remote storage or external services for training artifacts.
- Accepts a Python/CUDA environment with known compatibility limitations.
