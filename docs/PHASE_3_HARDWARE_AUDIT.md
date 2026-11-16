# NYXO-CODE Phase 3 Hardware and Backend Audit

**Audit date:** 2026-11-03  
**Project environment:** `C:\Users\Antplay\NYXO-CODE\.venv`  
**Phase:** 3 — tiny decoder-only Transformer reference implementation

## 1. Verified environment

| Item | Result | Status |
| --- | --- | --- |
| Operating system | Windows 10 Pro 64-bit, build 19045 | VERIFIED |
| Virtualization | QEMU guest | VERIFIED |
| Python | CPython 3.12.10 | VERIFIED |
| Virtual environment | Existing project `.venv` preserved | VERIFIED |
| CPU | Intel Xeon Gold 5220R guest allocation | VERIFIED in Phase 1 |
| Guest logical processors | 14 | VERIFIED in Phase 1 |
| Guest RAM | Approximately 24 GiB | VERIFIED in Phase 1 |
| Free disk at Phase 3 audit | Approximately 50 GiB after PyTorch installation | VERIFIED |
| NVIDIA GPU | NVIDIA GeForce RTX 5070 | VERIFIED |
| GPU VRAM | Approximately 11.94 GiB | VERIFIED in Phase 1 and PyTorch |
| GPU architecture | Blackwell | VERIFIED |
| Compute capability | 12.0 | VERIFIED |
| NVIDIA driver | 581.57 | VERIFIED in Phase 1 |
| CUDA Toolkit / `nvcc` | Not installed | NOT INSTALLED |
| `nvidia-smi` | NVML initialization error remains | FAILED |

## 2. PyTorch installation

Installed only into `.venv`:

```text
torch==2.11.0+cu128
numpy==2.5.4
```

PyTorch was selected from the official CUDA 12.8 wheel index because the Phase
1 audit identified Blackwell compute capability 12.0 and CUDA 12.8 as the first
native Blackwell toolkit baseline. The global Python installations were not
modified.

## 3. Framework-level GPU verification

The following checks succeeded:

```text
torch=2.11.0+cu128
torch.version.cuda=12.8
torch.cuda.is_available()=True
torch.cuda.device_count()=1
torch.cuda.get_device_name(0)=NVIDIA GeForce RTX 5070
torch.cuda.get_device_capability(0)=(12, 0)
CUDA matrix operation device=cuda:0
CUDA matrix operation mean=1024.0
```

This is the first verified PyTorch CUDA execution for NYXO-CODE. The selected
Phase 3 backend is `cuda:0`, with CPU fallback retained for tests and explicit
CPU runs.

## 4. Resource observations

- PyTorch package footprint in `.venv`: approximately 4.4 GB.
- Free project-volume space after installation: approximately 50 GB.
- The project remains under the existing zero-budget constraint.
- No CUDA Toolkit, paid service, pretrained weights, or dataset was added.

The large framework footprint is an authorized Phase 3 dependency and is
recorded here because it materially changes the storage baseline.

## 5. Backend decision

Use CUDA by default when `torch.cuda.is_available()` is true. Every model and
script must support an explicit `--device cpu` override so correctness tests do
not depend on the GPU. No training scale claim follows from the backend check;
this audit only verifies that PyTorch can execute a tensor operation on the
device.

## 6. Verification commands

```text
.venv/Scripts/python.exe --version
.venv/Scripts/python.exe -m pip show torch numpy
.venv/Scripts/python.exe -m pip check
nvidia-smi -q
nvcc --version
```

Framework-level probe:

```python
import torch

print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
print(torch.cuda.device_count())
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0))

x = torch.ones((1024, 1024), device="cuda")
y = x @ x
torch.cuda.synchronize()
print(y.device, y.mean().item())
```
