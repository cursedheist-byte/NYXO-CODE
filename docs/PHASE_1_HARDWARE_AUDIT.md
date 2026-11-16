# NYXO-CODE Phase 1 Hardware and Software Compatibility Audit

**Project:** NYXO-CODE  
**Audit scope:** Read-only hardware, software, storage, and compatibility verification  
**Audit date:** 2026-11-03  
**Project path:** `C:\Users\Antplay\NYXO-CODE`  
**Phase status:** Phase 1 audit complete; Phase 2 not started

## Status and confidence vocabulary

- **VERIFIED** — directly observed through a successful local query or a
  documented official source.
- **UNVERIFIED** — not available, not measured, or dependent on an assumption.
- **FAILED** — the requested check was attempted and failed.
- **NOT INSTALLED** — the component is absent from the inspected environment.
- **REQUIRES OWNER DECISION** — a next action would alter the environment,
  spend resources, or select a project policy.

Confidence is **High**, **Medium**, or **Low** and refers to the evidence for
that finding, not to an assumption about related components.

## 1. Executive summary

### Hardware verdict

**VERIFIED — High confidence:** The current environment exposes one NVIDIA
GeForce RTX 5070 with approximately 12 GiB of VRAM. Independent driver-level
queries report:

- GPU: `NVIDIA GeForce RTX 5070`
- VRAM: `12,820,938,752` bytes, approximately `11.94 GiB`
- Architecture: NVIDIA Blackwell
- Compute capability: `12.0`
- NVIDIA driver: `581.57` / Windows file version `32.0.15.8157`
- CUDA Driver API version: `13.0`
- GPUs visible through NVML: `1`

The exact GPU is no longer merely owner-reported. It was confirmed by Windows
display-device inventory, the NVIDIA registry record, direct NVML, and the CUDA
Driver API.

### `nvidia-smi` verdict

**FAILED — High confidence for the command path:** `nvidia-smi -q` and
`nvidia-smi --version` return `Failed to initialize NVML: Unknown Error`.

**VERIFIED — High confidence for the underlying driver path:** Direct loading
of `nvml.dll`, `nvmlInit_v2`, device enumeration, memory queries, and driver
queries all succeed. The GPU and NVIDIA management library are operational;
the precise reason the `nvidia-smi.exe` process reports an NVML error remains
unresolved. It is not evidence that the GPU is absent.

### Software verdict

- Windows 10 Pro 64-bit, build `19045`, running as a QEMU virtual machine.
- The guest exposes 14 logical processors and about 24.0 GiB visible RAM.
- Python 3.14.7 is active, with packages installed in the user site rather than
  an isolated project environment.
- Python 3.12.10 is also installed and currently has only pip in its inspected
  environment.
- PyTorch, TensorFlow, TensorBoard, Hugging Face Datasets, Transformers,
  FastAPI, Safetensors, CMake, Ninja, and `nvcc` are not installed or not
  available on PATH.
- Visual Studio Community 2022 with MSVC and MSBuild is installed, although its
  developer tools are not exposed in the current shell PATH.
- The target directory is not a Git repository.

### Compatibility verdict

**UNVERIFIED — High confidence:** PyTorch CUDA compatibility cannot be claimed
because PyTorch is not installed and no PyTorch tensor operation was run.

The NVIDIA driver and CUDA Driver API are operational. The recommended future
baseline is an isolated Python 3.12 environment with a current stable PyTorch
Windows wheel that supports Blackwell compute capability 12.0. The conservative
first candidate is the official CUDA 12.8-compatible build, with a current
CUDA 13.2-compatible build as an alternative requiring a smoke test.

### Feasibility verdict

- Tiny and small randomly initialized model experiments are feasible candidates
  after the software environment is approved and verified.
- A 100M-parameter model is a reasonable first meaningful training target,
  subject to sequence length, micro-batch, checkpointing, and measured
  throughput.
- 300M–500M training from scratch is conditional and high-risk on this single
  approximately 12 GiB GPU.
- 1B training from scratch is not a realistic single-GPU target under the
  currently exposed memory and approximately five-hour daily window.
- 2B–3B training from scratch is not feasible on the currently verified single
  GPU without materially different compute resources.

## 2. Verified hardware inventory

### 2.1 Host and guest environment

| Finding | Result | Status | Confidence | Evidence / uncertainty |
| --- | --- | --- | --- | --- |
| Operating system | Microsoft Windows 10 Pro, version `10.0.19045`, build `19045` | VERIFIED | High | `Win32_OperatingSystem`, `cmd.exe /c ver` |
| OS architecture | 64-bit | VERIFIED | High | OS query and Python AMD64 |
| Current shell view | MINGW64/MSYS on Windows x86_64 | VERIFIED | High | `uname -a` |
| Virtualization | Hypervisor present; manufacturer `QEMU`; model `Standard PC (Q35 + ICH9, 2009)` | VERIFIED | High | `Win32_ComputerSystem` |
| Physical host model | Not exposed to the guest | UNVERIFIED | High | QEMU guest identity does not identify the physical host |
| CPU model | Intel(R) Xeon(R) Gold 5220R CPU @ 2.20GHz | VERIFIED | High | Two `Win32_Processor` records |
| Guest CPU packages | 2 | VERIFIED | High | `NumberOfProcessors: 2` |
| Exposed physical-core slots | 14 total, 7 per reported processor record | VERIFIED | High | `NumberOfCores: 7` for each record |
| Exposed logical processors | 14 total | VERIFIED | High | `NumberOfLogicalProcessors: 7` for each record |
| Physical host CPU topology | Unknown | UNVERIFIED | High | Guest allocation is not host topology |
| Total physical memory exposed | `25,727,832,064` bytes, approximately `23.95 GiB` | VERIFIED | High | `Win32_ComputerSystem.TotalPhysicalMemory` |
| Visible memory | `25,124,836 KiB`, approximately `23.96 GiB` | VERIFIED | High | `Win32_OperatingSystem.TotalVisibleMemorySize` |
| Free physical memory at audit | `10,784,448 KiB`, approximately `10.28 GiB` | VERIFIED | High | Point-in-time OS query |
| Physical host RAM | Unknown | UNVERIFIED | High | Only guest allocation is visible |

The CPU and RAM figures are resources exposed to this Windows guest. They must
not be interpreted as the cloud provider's full physical-host capacity.

### 2.2 Storage

| Finding | Result | Status | Confidence |
| --- | --- | --- | --- |
| System/project volume | `C:` NTFS | VERIFIED | High |
| Volume capacity | `536,055,115,776` bytes, approximately 499.3 GiB | VERIFIED | High |
| Free capacity at audit | `61,679,751,168` bytes, approximately 57.4 GiB | VERIFIED | High |
| Utilization | Approximately 88.5% used | VERIFIED | High |
| Project directory size | Approximately 117 KiB | VERIFIED | High |
| Separate dataset volume | None exposed by inspected logical-disk query | UNVERIFIED | Medium |
| Storage throughput | Not measured | UNVERIFIED | High |
| Temporary directory size | Approximately 5.8 GiB, on the same `C:` volume | VERIFIED | Medium |

Storage throughput was intentionally not benchmarked. A meaningful write
benchmark would create and delete a test file, while this audit was restricted
to non-invasive inspection. The available free capacity is the immediate
constraint.

## 3. GPU and CUDA diagnostics

### 3.1 GPU inventory

| Finding | Result | Status | Confidence | Evidence |
| --- | --- | --- | --- | --- |
| GPU count | 1 NVIDIA CUDA device | VERIFIED | High | Direct NVML and CUDA Driver API |
| Exact model | NVIDIA GeForce RTX 5070 | VERIFIED | High | WMI, PnP, registry, NVML, CUDA Driver API |
| Vendor | NVIDIA | VERIFIED | High | WMI/PnP and NVML |
| VRAM total | `12,820,938,752` bytes, approximately `11.94 GiB` | VERIFIED | High | NVML and 64-bit registry value |
| VRAM free at audit | `10,435,444,736` bytes, approximately `9.72 GiB` | VERIFIED | High | Point-in-time NVML query |
| VRAM used at audit | `2,385,494,016` bytes, approximately `2.22 GiB` | VERIFIED | High | Point-in-time NVML query |
| Architecture | NVIDIA Blackwell | VERIFIED | High | Official NVIDIA RTX 5070 specification |
| Compute capability | `12.0` | VERIFIED | High | NVML and CUDA Driver API |
| CUDA device count | 1 | VERIFIED | High | CUDA Driver API `cuDeviceGetCount` |
| NVIDIA driver package | `581.57` | VERIFIED | High | Direct NVML `nvmlSystemGetDriverVersion` |
| Windows driver file | `32.0.15.8157` | VERIFIED | High | `nvcuda.dll`, `nvlddmkm.sys`, WMI signed-driver record |
| NVIDIA management library | `nvml.dll` loads and initializes successfully | VERIFIED | High | `nvmlInit_v2` returned status 0 / Success |
| `nvidia-smi` executable | Reports `Failed to initialize NVML: Unknown Error` | FAILED | High | `nvidia-smi -q`, `nvidia-smi --version` |
| Exact cause of `nvidia-smi` failure | Not isolated | UNVERIFIED | High | Direct NVML succeeds, executable details unavailable |

The Windows WMI `AdapterRAM` field reported approximately 4.0 GB because it is
not a reliable 64-bit VRAM field for this device. The exact VRAM value here
comes from direct NVML and the 64-bit NVIDIA registry value.

### 3.2 CUDA driver and toolkit

| Finding | Result | Status | Confidence | Evidence / uncertainty |
| --- | --- | --- | --- | --- |
| CUDA driver DLL | `C:\Windows\System32\nvcuda.dll` present | VERIFIED | High | File query and successful API load |
| CUDA Driver API initialization | `cuInit(0)` returned 0 | VERIFIED | High | Direct ctypes probe |
| CUDA Driver API version | Raw `13000`, interpreted as `13.0` | VERIFIED | High | `cuDriverGetVersion` |
| CUDA toolkit install | No NVIDIA CUDA Toolkit directory found | NOT INSTALLED | High | Filesystem query |
| CUDA compiler | `nvcc` not found | NOT INSTALLED | High | PATH query and invocation |
| CUDA toolkit version | None available | NOT INSTALLED | High | No `nvcc` or toolkit directory |
| Python framework CUDA runtime | Not tested | UNVERIFIED | High | PyTorch absent |
| Blackwell toolkit baseline | CUDA 12.8 or newer | VERIFIED from official source | High | NVIDIA matrix lists Blackwell 12.0 first support at CUDA 12.8 |

The installed driver can expose the CUDA Driver API without the full CUDA
Toolkit. That may be sufficient for a packaged framework, but it is not
sufficient for compiling custom CUDA/C++ extensions.

### 3.3 `nvidia-smi` investigation

The audit found this split:

```text
nvidia-smi.exe -> FAILED with Unknown Error
nvml.dll direct -> VERIFIED, one device and complete memory/driver data
nvcuda.dll direct -> VERIFIED, one device and compute capability 12.0
```

The exact executable failure remains an operational blocker for routine GPU
monitoring. It should be investigated before long training runs, but it does
not prove that the GPU is absent.

## 4. Python environment inventory

### 4.1 Interpreters and isolation

| Finding | Result | Status | Confidence |
| --- | --- | --- | --- |
| Active interpreter | `C:\Python314\python.exe` | VERIFIED | High |
| Active Python | CPython 3.14.7, 64-bit AMD64 | VERIFIED | High |
| Active pip | pip 26.2.1 | VERIFIED | High |
| Additional interpreter | `C:\Users\Antplay\AppData\Local\Programs\Python\Python312\python.exe` | VERIFIED | High |
| Additional Python | CPython 3.12.10, 64-bit | VERIFIED | High |
| Python 3.12 pip | pip 25.0.1 | VERIFIED | High |
| Active virtual environment | None detected; `VIRTUAL_ENV` absent | UNVERIFIED | Medium |
| Candidate venvs under inspected user tree | None found within audit search depth | UNVERIFIED | Medium |
| Conda environment active | No `CONDA` marker observed | UNVERIFIED | Medium |
| Project-specific environment | None | NOT INSTALLED | High |
| Reproducible lock file | None | NOT INSTALLED | High |

Python 3.14 packages are imported from the user site at
`C:\Users\Antplay\AppData\Roaming\Python\Python314\site-packages`, not from
a project-specific environment. This is a reproducibility risk.

### 4.2 Relevant installed packages under Python 3.14

| Package | Version / result | Status | Notes |
| --- | --- | --- | --- |
| NumPy | 2.5.4 | VERIFIED | Importable |
| SciPy | 1.18.1 | VERIFIED | Importable |
| Pillow | 12.3.0 | VERIFIED | Importable |
| PyYAML | 6.0.3 | VERIFIED | Installed |
| Tokenizers | 0.23.3 | VERIFIED | Importable; candidate for later tokenizer work |
| Pytest | 9.1.1 | VERIFIED | Importable |
| Packaging | 26.3 | VERIFIED | Importable |
| Hugging Face Datasets | Not installed | NOT INSTALLED | No `datasets` module found |
| PyTorch | Not installed | NOT INSTALLED | No `torch` module found |
| TensorFlow | Not installed | NOT INSTALLED | No `tensorflow` module found |
| Transformers | Not installed | NOT INSTALLED | No `transformers` module found |
| TensorBoard | Not installed | NOT INSTALLED | No `tensorboard` module found |
| FastAPI | Not installed | NOT INSTALLED | Not required for this audit |
| Safetensors | Not installed | NOT INSTALLED | Not required for this audit |
| Triton | Not installed | NOT INSTALLED | Not required for this audit |
| Setuptools | Not found by `pip show` | NOT INSTALLED | Build dependency setup is pending |
| Wheel | Not found by `pip show` | NOT INSTALLED | Build dependency setup is pending |
| CMake Python package | Not installed | NOT INSTALLED | Native executable also not found |
| Ninja Python package | Not installed | NOT INSTALLED | Native executable also not found |

Python 3.12 currently contains only pip 25.0.1 in the inspected package list.
That makes it a clean candidate for a future project environment, subject to
owner approval and package installation checks.

### 4.3 Python-version suitability

**Finding: Python 3.14.7 is partially suitable but is not recommended as the
project baseline.**

Evidence:

- The current Python 3.14 environment successfully runs NumPy, SciPy, Pillow,
  Tokenizers, PyYAML, and Pytest.
- The official PyTorch 2.15 release announcement states support for Python
  3.11 through 3.15.
- The official PyTorch local-install page still states Windows support for
  Python 3.9–3.12. These official pages are not fully aligned for the latest
  release.
- NYXO-CODE needs a stable Windows/CUDA/custom-extension path, not only an
  interpreter that imports a few packages.

**Recommendation:** use the already installed Python 3.12.10 for the first
NYXO-CODE project environment. Do not downgrade or modify Python during this
audit. Python 3.14 may remain available for unrelated work.

## 5. PyTorch and CUDA compatibility

### 5.1 PyTorch status

| Check | Result | Status | Confidence |
| --- | --- | --- | --- |
| `torch` import | Module not found | NOT INSTALLED | High |
| `torch.__version__` | Not available | NOT INSTALLED | High |
| `torch.version.cuda` | Not available | NOT INSTALLED | High |
| `torch.cuda.is_available()` | Not executable | NOT INSTALLED | High |
| `torch.cuda.device_count()` | Not executable | NOT INSTALLED | High |
| GPU tensor operation | Not run | UNVERIFIED | High |
| GPU execution verification through PyTorch | Not run | UNVERIFIED | High |

No PyTorch compatibility claim is made. The direct CUDA/NVML probes prove that
the system driver can expose the GPU, not that a particular PyTorch wheel will
load or execute correctly.

### 5.2 Recommended CUDA/PyTorch combination

**Recommended baseline after owner approval:**

```text
Python:       3.12.10, isolated virtual environment
PyTorch:      current stable Windows x64 release from the official installer
CUDA wheel:   prefer an official CUDA 12.8-compatible build (cu128) when available
Fallback:     official current CUDA 13.2-compatible build (cu132), smoke-tested first
Driver:       retain the verified NVIDIA 581.57 driver unless a later change is approved
```

Rationale:

1. NVIDIA identifies the RTX 5070 as Blackwell with CUDA capability 12.0.
2. NVIDIA's architecture matrix lists CUDA 12.8 as the first toolkit support
   for Blackwell.
3. The installed driver exposes CUDA Driver API 13.0 and is version 581.57.
4. PyTorch 2.15's official release material describes CUDA 13.2 as its default
   wheel and CUDA 13.4 Windows wheels as available, but the exact Windows wheel
   and driver interaction must still be tested locally.
5. A CUDA Toolkit installation is not required merely to run a packaged
   PyTorch wheel, but it is required later for compiling custom CUDA/C++ code.

The first smoke test must use the selected official wheel and record:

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

This command is a later environment prerequisite and was not run during this
audit.

## 6. Development environment audit

| Component | Result | Status | Confidence | Notes |
| --- | --- | --- | --- | --- |
| Git | Git 2.55.0.windows.3 | VERIFIED | High | Executable available on PATH |
| Target Git repository | Not a Git repository | VERIFIED | High | `git status` returns fatal not-a-repository |
| Visual Studio | Community 2022, version 17.14.41 | VERIFIED | High | `vswhere.exe` reports complete, launchable installation |
| MSVC | `14.44.35207` `cl.exe` files present | VERIFIED | High | Installed under VS VC tools; not on current shell PATH |
| MSBuild | Present under Visual Studio | VERIFIED | High | `MSBuild/Current/Bin/MSBuild.exe` |
| CMake | Not found on PATH or inspected VS tree | NOT INSTALLED | High | No executable found |
| Ninja | Not found on PATH or inspected Python packages | NOT INSTALLED | High | No executable found |
| CUDA Toolkit | Not installed | NOT INSTALLED | High | No toolkit directory or `nvcc` |
| C++ build path | Present but not activated in current shell | VERIFIED | High | Future builds need VS Developer Command Prompt or explicit setup |
| Python build dependencies | `packaging` present; `setuptools`, `wheel`, `pybind11` absent | NOT INSTALLED | High | No installation performed |

The C++ compiler is available on disk. Its absence from the current PATH is an
environment-shell issue, not proof that Visual Studio lacks the toolchain.

## 7. Storage analysis and dataset feasibility

### 7.1 Current capacity

The project shares a nearly full `C:` NTFS volume:

```text
Capacity: 536,055,115,776 bytes  (~499.3 GiB)
Free:     61,679,751,168 bytes   (~57.4 GiB)
Used:     approximately 88.5%
Project:  approximately 117 KiB
```

The free space is enough for source code, tokenizer experiments, tiny model
checkpoints, and carefully managed small datasets. It is not a comfortable
working area for large raw corpora, processed shards, optimizer checkpoints,
multiple model revisions, and TensorBoard outputs at the same time.

### 7.2 Approximate parameter storage

These values are planning arithmetic, not measured artifacts. They use decimal
GB for readability and exclude metadata, activations, framework overhead, and
duplicate checkpoints.

| Parameters | FP16/BF16 weights | Approx. 4-bit base with overhead | Adam mixed-precision state before activations* |
| ---: | ---: | ---: | ---: |
| 100M | 0.20 GB | 0.06–0.08 GB | 1.6–2.0 GB |
| 300M | 0.60 GB | 0.18–0.24 GB | 4.8–6.0 GB |
| 500M | 1.00 GB | 0.30–0.40 GB | 8.0–10.0 GB |
| 1B | 2.00 GB | 0.60–0.80 GB | 16–20 GB |
| 2B | 4.00 GB | 1.20–1.60 GB | 32–40 GB |
| 3B | 6.00 GB | 1.80–2.40 GB | 48–60 GB |

\* The optimizer column uses a rough 16–20 bytes per parameter planning model
for mixed-precision Adam-style training and excludes activations. Actual
memory depends on optimizer implementation, precision, sharding, master
weights, sequence length, and checkpoint format.

Storage implications:

- A 2B optimizer checkpoint can consume most of the current free volume before
  data shards or a second checkpoint are considered.
- A 3B optimizer checkpoint can approach the entire remaining free space.
- Raw and processed datasets must not be stored together indefinitely on this
  volume without a storage budget and cleanup policy.
- Checkpoint rotation, manifest storage, and experiment outputs require an
  explicit quota before training begins.

### 7.3 Storage blockers

| Finding | Status | Confidence | Required response |
| --- | --- | --- | --- |
| Long-running training storage is comfortable | UNVERIFIED | High | Measure data/checkpoint sizes and set quotas before training |
| Separate dataset/checkpoint volume exists | UNVERIFIED | Medium | Owner/cloud-provider confirmation required |
| Storage throughput is adequate | UNVERIFIED | High | Run an approved non-destructive benchmark later |
| Current free space supports 2B–3B training artifacts | No comfortable artifact plan fits within current free space | FAILED | Medium | Use expanded storage or a much smaller experiment |

## 8. Model and architecture feasibility matrix

### 8.1 Assumptions

The following matrix assumes the verified single GPU has approximately 12 GiB
VRAM and uses a dense decoder-only Transformer with RoPE, RMSNorm, a gated
feed-forward network, and a memory-efficient attention variant. It does not
assume a particular context length, batch size, activation checkpointing,
offload method, or kernel implementation.

- FP16/BF16 weight estimate: 2 bytes per parameter.
- 4-bit base estimate: approximately 0.5–0.7 bytes per parameter including
  quantization metadata.
- Full-training state estimate: approximately 16–20 bytes per parameter before
  activations for an Adam-style mixed-precision setup.
- LoRA/QLoRA are adaptation methods for an existing checkpoint; they are not a
  replacement for random-initialization pretraining.

All feasibility judgments below are **UNVERIFIED analytical assessments** until
the selected software stack runs controlled memory and throughput tests.

### 8.2 Size matrix

| Model size | FP16/BF16 weight-only inference | Full fine-tuning on ~12 GiB | LoRA | QLoRA | From-scratch training | Assessment | Classification |
| ---: | --- | --- | --- | --- | --- | --- | --- |
| 100M | Likely fits comfortably | Likely feasible with short context and micro-batching | Feasible candidate | Feasible candidate | **Recommended first meaningful target** | Highest-confidence useful scale | UNVERIFIED |
| 300M | Likely fits comfortably | Conditional; activations and context may make it tight | Likely feasible | Likely feasible | Conditional with aggressive memory control | Possible, but requires measurement | UNVERIFIED |
| 500M | Likely fits | Likely difficult without checkpointing/offload | Likely feasible | Likely feasible | High-risk on one 12 GiB GPU | Not the first target | UNVERIFIED |
| 1B | Weight-only fits; context/KV cache are material | Not realistic on one 12 GiB GPU | Conditional with careful memory limits | Plausible memory-wise, quality/throughput unverified | Not realistic on current single-GPU budget | Adaptation is separate from pretraining | UNVERIFIED |
| 2B | Conditional; short context or quantization likely needed | Not feasible on current single GPU | Conditional with quantization/offload | Plausible only as a later experiment | Not feasible under current evidence | Requires larger compute/storage plan | REQUIRES OWNER DECISION |
| 3B | Conditional; quantization likely required for comfortable serving | Not feasible on current single GPU | Conditional with substantial constraints | Possible only as a memory experiment, not promised | Not feasible under current evidence | Outside current Phase 1 budget | REQUIRES OWNER DECISION |

### 8.3 Interpretation by training mode

#### Inference

Weight-only loading is not a complete serving test. KV cache, context length,
temporary workspaces, image features, allocator fragmentation, and concurrent
requests consume additional memory. A 2B–3B model may fit in quantized form
while still failing the desired context or throughput target.

#### Full fine-tuning

Full fine-tuning requires weights, gradients, optimizer state, activation
memory, and temporary buffers. Raw model weight size is therefore a poor proxy
for feasibility. 1B–3B full fine-tuning should not be planned for this GPU
without a measured sharded/offload design and materially more compute.

#### LoRA and QLoRA

LoRA reduces trainable adapter state. QLoRA reduces the frozen base-model
memory further through quantization. Both may make later adaptation of a
checkpoint possible, but neither trains the NYXO-CODE foundation model from
random initialization. They also do not eliminate activation memory or compute
time.

#### Training from scratch

The first trainable target should be 100M or smaller. A 300M experiment can be
considered after the pipeline demonstrates restartability and measured memory
headroom. 500M and above require evidence, not ambition alone. 2B–3B training
from scratch requires a new compute and storage decision.

### 8.4 Architecture-specific feasibility

| Proposed component | Feasibility on current environment | Status | Notes |
| --- | --- | --- | --- |
| Dense decoder-only Transformer | Suitable for tiny/small prototypes | UNVERIFIED | Planning direction documented; implementation untested |
| RoPE | Suitable for prototype experiments | UNVERIFIED | Requires numerical and long-context tests |
| RMSNorm | Suitable for prototype experiments | UNVERIFIED | Requires numerical stability tests |
| Gated feed-forward network | Suitable for prototype experiments | UNVERIFIED | Increases activation/parameter cost relative to a plain MLP |
| Attention-efficiency variant | Suitable for later comparison | UNVERIFIED | GQA/MQA can reduce KV memory; implementation choice is open |
| Modular vision encoder/projector | Small adapter experiments are plausible | UNVERIFIED | Full visual training depends on encoder, image resolution, and data |
| Mixture of Experts | Not a first target | REQUIRES OWNER DECISION | Adds routing, memory, and debugging complexity before baseline evidence |
| 2B–3B final ambition | Not supported by current compute evidence | REQUIRES OWNER DECISION | Must remain an ambition, not a Phase 2 target |

## 9. Identified blockers and decisions

| Blocker / decision | Classification | Impact |
| --- | --- | --- |
| PyTorch is not installed | NOT INSTALLED | No framework-level CUDA verification or model work can begin |
| Python 3.14 active environment is not isolated | UNVERIFIED | Package provenance and reproducibility are weak |
| Python 3.14 versus Windows PyTorch guidance is inconsistent | REQUIRES OWNER DECISION | Select Python 3.12 baseline or accept newer compatibility risk |
| `nvidia-smi` fails | FAILED | Routine monitoring and standard diagnostics are impaired |
| Direct NVML/CUDA driver paths work | VERIFIED | GPU execution remains technically promising |
| CUDA Toolkit and `nvcc` absent | NOT INSTALLED | Custom CUDA/C++ extensions cannot be compiled yet |
| CMake and Ninja absent | NOT INSTALLED | Native build workflows are incomplete |
| Current storage has approximately 57.4 GiB free | VERIFIED | Large datasets and multi-checkpoint training are constrained |
| Storage throughput not measured | UNVERIFIED | Data-loader performance is unknown |
| Target is not a Git repository | VERIFIED | Experiment/code revision identity is unavailable |
| No lock file or project environment exists | NOT INSTALLED | Reproducibility setup is pending |
| Physical host resources are hidden by QEMU | UNVERIFIED | Cloud allocation cannot be extrapolated beyond guest limits |

## 10. Recommended software stack

The following is a recommendation, not an installation record.

| Layer | Recommendation | Status |
| --- | --- | --- |
| OS for immediate research | Keep current Windows guest for environment and tokenizer work | REQUIRES OWNER DECISION |
| Python | Python 3.12.10 in a new project-specific virtual environment | REQUIRES OWNER DECISION |
| Tensor framework | Current stable PyTorch Windows x64 build with verified CUDA support | REQUIRES OWNER DECISION |
| CUDA wheel | Prefer official `cu128`; test official `cu132` if that is the current supported wheel | REQUIRES OWNER DECISION |
| NVIDIA driver | Keep 581.57 during initial compatibility testing | VERIFIED |
| CUDA Toolkit | Defer until custom CUDA/C++ extensions are needed | NOT INSTALLED |
| NumPy | Use existing compatible NumPy after environment isolation | VERIFIED outside project environment |
| Tokenizers | Existing Tokenizers 0.23.3 is a candidate; pin it later | VERIFIED outside project environment |
| Dataset utilities | Add Hugging Face Datasets only after data-policy approval | NOT INSTALLED |
| Tests | Pytest is available globally; install a pinned project copy later | VERIFIED outside project environment |
| Telemetry | TensorBoard later, paired with machine-readable run records | NOT INSTALLED |
| Native builds | Visual Studio MSVC/MSBuild present; CMake/Ninja absent | UNVERIFIED |
| Version control | Initialize Git only with owner approval | REQUIRES OWNER DECISION |

## 11. Recommended Python version

**Recommendation: Python 3.12.10.**

Reasons:

1. It is already installed locally.
2. It is the highest version explicitly included in the Windows Python range
   stated on the official PyTorch local-install page.
3. It has a clean inspected package state, avoiding the active Python 3.14
   user-site package mixture.
4. It reduces risk for native extensions and older ecosystem components while
   still providing modern language/runtime support.

Python 3.14.7 is not rejected permanently. The current PyTorch 2.15 release
announcement says Python 3.11–3.15 are supported, but the official Windows
installation guidance has not fully converged with that release-specific
statement. Python 3.12 is the more conservative baseline for NYXO-CODE.

## 12. Phase 2 prerequisites

Phase 2 in the approved roadmap is tokenizer research and implementation. It
must not start automatically from this report. After explicit owner approval,
the exact prerequisite sequence is:

1. Approve this audit and the Python 3.12 baseline.
2. Create an isolated Python 3.12 project environment without changing the
   global Python 3.14 installation.
3. Install only the approved, pinned Phase 2 dependencies.
4. Select the official PyTorch wheel only if Phase 2 experiments require it;
   otherwise keep tokenizer work independent from GPU framework installation.
5. Run the PyTorch smoke test in Section 5.2 if PyTorch is installed.
6. Resolve the `nvidia-smi` monitoring failure or document an approved
   alternative monitoring path before long GPU jobs.
7. Initialize Git and create dependency/environment records if approved.
8. Establish storage quotas and checkpoint/data locations before acquiring data.
9. Confirm tokenizer data sources and licensing before downloading any corpus.
10. Begin Phase 2 tokenizer experiments only after the above checks pass.

The exact next project task is therefore **owner approval of this audit and an
approved, isolated Python 3.12 environment setup**. Phase 3 model implementation
and all training remain outside this audit.

## 13. Evidence and exact verification commands

The following read-only commands were executed during this audit. Values and
results are snapshots and may change between runs.

### 13.1 OS, CPU, RAM, and storage

```text
uname -a
cmd.exe /c ver
cmd.exe /c systeminfo

powershell.exe -NoProfile -Command '$os=Get-CimInstance Win32_OperatingSystem; $cs=Get-CimInstance Win32_ComputerSystem; $cpu=Get-CimInstance Win32_Processor; $os | Select-Object Caption,Version,BuildNumber,OSArchitecture,InstallDate,LastBootUpTime; $cs | Select-Object Manufacturer,Model,SystemType,TotalPhysicalMemory,NumberOfLogicalProcessors,NumberOfProcessors,HypervisorPresent,VirtualizationFirmwareEnabled; $cpu | Select-Object Name,Manufacturer,Architecture,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed'

powershell.exe -NoProfile -Command 'Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | Select-Object DeviceID,FileSystem,Size,FreeSpace,VolumeName'

df -h .
du -sh .
```

### 13.2 Standard NVIDIA and CUDA tools

```text
nvidia-smi -q
nvidia-smi --version
nvcc --version
```

Observed standard-tool result:

```text
Failed to initialize NVML: Unknown Error
nvcc: command not found
```

### 13.3 Independent Windows GPU inventory

```text
powershell.exe -NoProfile -Command 'Get-CimInstance Win32_VideoController | Select-Object Name,AdapterCompatibility,AdapterRAM,DriverVersion,DriverDate,VideoProcessor,Status'

powershell.exe -NoProfile -Command 'Get-PnpDevice -Class Display | Select-Object Status,Class,FriendlyName,Manufacturer,ProblemCode'

powershell.exe -NoProfile -Command '$paths=Get-ChildItem "HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"; foreach ($p in $paths) { $x=Get-ItemProperty $p.PSPath -ErrorAction SilentlyContinue; if ($x.DriverDesc -match "NVIDIA") { $x | Select-Object DriverDesc,ProviderName,DriverVersion,HardwareInformation.MemorySize,HardwareInformation.qwMemorySize } }'
```

### 13.4 Direct NVML and CUDA Driver API verification

The audit used Python `ctypes` to load the already-installed Windows driver
libraries without installing packages or changing the environment. The calls
were:

```text
ctypes.WinDLL("nvml.dll")
nvmlInit_v2()
nvmlDeviceGetCount_v2()
nvmlDeviceGetHandleByIndex_v2()
nvmlDeviceGetName()
nvmlDeviceGetMemoryInfo()
nvmlSystemGetDriverVersion()
nvmlSystemGetCudaDriverVersion()
nvmlDeviceGetCudaComputeCapability()

ctypes.WinDLL("nvcuda.dll")
cuInit(0)
cuDeviceGetCount()
cuDeviceGet()
cuDeviceGetName()
cuDeviceTotalMem_v2()
cuDeviceGetAttribute(75)  # compute capability major
cuDeviceGetAttribute(76)  # compute capability minor
cuDriverGetVersion()
```

Key results:

```text
nvmlInit_v2_status=0 (Success)
device_count=1
name=NVIDIA GeForce RTX 5070
total=12820938752 bytes
free=10435444736 bytes
used=2385494016 bytes
driver_version=581.57
cuda_driver_version_raw=13000 (13.0)
compute_capability=12.0

cuInit_status=0
cuDeviceGetCount_status=0
device_count=1
cuDeviceTotalMem_v2=12820480000 bytes
compute_capability=12.0
```

The two total-memory values differ by a small reporting-unit amount but both
round to approximately 11.94 GiB and identify the same device.

### 13.5 Python and package inspection

```text
python --version
python -m pip --version
py -0p
python -m pip list --format=freeze
py -3.12 -m pip list --format=freeze
```

Module availability was checked without installing or importing absent ML
frameworks:

```python
import importlib.util
for name in ["torch", "tensorflow", "numpy", "tokenizers", "datasets",
             "transformers", "pytest", "tensorboard", "fastapi",
             "PIL", "safetensors", "triton"]:
    print(name, importlib.util.find_spec(name))
```

### 13.6 Build tools and Visual Studio

```text
git --version
where nvidia-smi
where nvcc
where cmake
where ninja
where cl
where MSBuild

"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -products "*" -format json
"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -products "*" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -format json
```

### 13.7 Official compatibility references

- NVIDIA GeForce RTX 5070 specifications:  
  <https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/>
- NVIDIA CUDA compute capabilities:  
  <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html>
- NVIDIA CUDA Toolkit release notes and driver compatibility:  
  <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html>
- PyTorch official local installation guidance:  
  <https://pytorch.org/get-started/locally/>
- PyTorch 2.15 official release information:  
  <https://pytorch.org/blog/pytorch-2-15-release-blog/>

## Final audit conclusion

The hardware uncertainty from Phase 0 is resolved: the environment exposes a
working NVIDIA RTX 5070 with approximately 12 GiB VRAM, Blackwell architecture,
compute capability 12.0, and an operational CUDA driver path. Standard
`nvidia-smi` monitoring is still broken and should be fixed or replaced before
long jobs.

The software environment is not ready for model implementation. PyTorch is not
installed, the active Python 3.14 environment is not isolated, CUDA Toolkit and
native build helpers are incomplete, the target is not a Git repository, and
storage is nearly full.

**Phase 2 recommendation:** after explicit owner approval, create a clean
Python 3.12 project environment, install only the approved tokenizer and
framework dependencies, run the PyTorch CUDA smoke test if needed, resolve
GPU-monitoring/storage decisions, and then begin tokenizer research. No Phase 2
work has been started by this audit.
