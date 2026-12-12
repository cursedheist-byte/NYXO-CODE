# NYXO-CODE

NYXO-CODE is an independently developed, coding-specialized multimodal language
model research and product project. Its purpose is to understand a developer's
intent, reason about software, work across codebases, interpret relevant visual
references, and assist with reliable software engineering workflows.

> **Current status: model and training experiments are in progress.** The current checkpoints are experimental; no production coding capability, benchmark result, or commercial readiness is claimed here.
>
> The repository contains configurable decoder-only models, dataset input, resumable training, validation/loss tracking, and evaluation tooling.
> Approved production data rights, a production-grade coding model, and commercial readiness have not been established.

## Vision

NYXO-CODE is designed around exceptional understanding, strong reasoning,
powerful programming ability, visual intelligence, and efficient execution.
Parameter count is a secondary consideration. The system should understand
what a user intends before producing code, preserve relevant project context,
recognize uncertainty, and use evidence such as tests and error output to
revise its work.

The initial language priorities are Python, JavaScript, TypeScript, C, C++,
Java, C#, Rust, Go, SQL, HTML, and CSS. The system must also support English,
Hindi, Hinglish, informal language, imperfect grammar, and incomplete requests
as part of its instruction-understanding work.

## Phase 0 objectives

- Establish the project identity, scope, constraints, and success criteria.
- Define a modular architecture that separates the foundation model, visual
  pathway, evaluation infrastructure, and future software-engineering agent.
- Record hardware facts and unknowns without guessing.
- Establish dataset provenance, licensing, privacy, quality, and contamination
  requirements before data is acquired.
- Define reproducible benchmark methodology before performance claims are made.
- Create an approval-gated roadmap for incremental implementation.

## Development principles

1. **Understand first.** Convert requests into requirements and surface
   ambiguity before implementation.
2. **Reason with evidence.** Use decomposition, tests, logs, and measured
   experiments rather than persuasive but unsupported explanations.
3. **Engineer incrementally.** Each stage has deliverables, automated checks,
   documentation, and an approval gate.
4. **Train independently.** NYXO-CODE will be implemented and trained from
   random initialization. Pretrained model weights are not a foundation for
   this project.
5. **Measure actual capability.** Public and custom evaluations are first-class
   project infrastructure.
6. **Protect data and control.** Dataset licenses, provenance, privacy,
   checkpoint ownership, and agent permissions are explicit concerns.

## Repository map

```text
NYXO-CODE/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── docs/
├── configs/
│   ├── model/
│   ├── tokenizer/
│   ├── training/
│   └── evaluation/
├── src/
│   ├── tokenizer/
│   ├── model/
│   ├── vision/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   └── agent/
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── manifests/
├── checkpoints/
├── experiments/
├── tests/
├── scripts/
└── outputs/
```

The directories are organizational scaffolding only. Empty implementation
directories intentionally contain no placeholder AI behavior.

## Documentation index

- [Master specification](docs/MASTER_SPECIFICATION.md) — complete product and
  research requirements.
- [System architecture](docs/SYSTEM_ARCHITECTURE.md) — proposed modules,
  interfaces, data flow, and architecture alternatives.
- [Development roadmap](docs/DEVELOPMENT_ROADMAP.md) — phases, dependencies,
  deliverables, and approval gates.
- [Hardware and compute](docs/HARDWARE_AND_COMPUTE.md) — verified observations,
  unknowns, feasibility, and compute planning.
- [Benchmark strategy](docs/BENCHMARK_STRATEGY.md) — evaluation methodology and
  performance tracking.
- [Dataset policy](docs/DATASET_POLICY.md) — licensing, provenance, quality,
  privacy, and split controls.
- [Decision log](docs/DECISION_LOG.md) — decisions, proposals, alternatives,
  and owner approvals.
- [Project status](docs/PROJECT_STATUS.md) — the current phase, blockers, and
  next step.
- [AI agent rules](docs/AI_AGENT_RULES.md) — operating rules for future coding
  agents.
- [Tokenizer research](docs/TOKENIZER_RESEARCH.md) — candidate comparison and
  architecture decision.
- [Tokenizer specification](docs/TOKENIZER_SPECIFICATION.md) — tokenizer
  interface, special tokens, artifacts, and versioning.
- [Tokenizer evaluation](docs/TOKENIZER_EVALUATION.md) — reproducible fixture
  metrics and limitations.
- [Phase 2 completion report](docs/PHASE_2_COMPLETION_REPORT.md) — implementation
  summary, checks, and handoff status.
- [Model architecture](docs/MODEL_ARCHITECTURE.md) — Phase 3 reference-model
  design and boundaries.
- [Phase 3 hardware audit](docs/PHASE_3_HARDWARE_AUDIT.md) — verified PyTorch and
  CUDA backend evidence.
- [Phase 3 implementation report](docs/PHASE_3_IMPLEMENTATION_REPORT.md) —
  model, training, generation, and test results.
- [Phase 4 data pipeline design](docs/PHASE_4_DATA_PIPELINE_DESIGN.md) —
  provenance, preprocessing, streaming, and training boundaries.
- [Phase 4 manifest specification](docs/DATA_MANIFEST_SPECIFICATION.md) and
  [preprocessing specification](docs/DATA_PREPROCESSING_SPECIFICATION.md).
- [Phase 4 training specification](docs/TRAINING_PIPELINE_SPECIFICATION.md),
  [checkpoint recovery](docs/CHECKPOINT_AND_RECOVERY.md), and
  [telemetry](docs/TRAINING_TELEMETRY.md).
- [Phase 4 completion report](docs/PHASE_4_COMPLETION_REPORT.md) — actual
  synthetic-pipeline results, limitations, and handoff.
- [Phase 5 readiness report](docs/PHASE_5_READINESS_REPORT.md) — verified
  baseline, scaling feasibility, measurements, and approval gates.
- [Phase 5 experiment plan](docs/PHASE_5_EXPERIMENT_PLAN.md) — controlled
  pilots and stop conditions.
- [Phase 5A completion report](docs/PHASE_5A_COMPLETION_REPORT.md) — first 5M
  model design, measurements, recovery, and stop decision.
- [Phase 5A parameter/resource/results documents](docs/PHASE_5A_PARAMETER_ANALYSIS.md),
  [resource measurements](docs/PHASE_5A_RESOURCE_MEASUREMENTS.md), and
  [experiment results](docs/PHASE_5A_EXPERIMENT_RESULTS.md).
- [Phase 5B completion report](docs/PHASE_5B_COMPLETION_REPORT.md) — coding data,
  quality, provenance, evaluation foundation, and baseline.
- [Phase 5B coding strategy](docs/PHASE_5B_CODING_DATA_STRATEGY.md),
  [task schema](docs/CODING_TASK_SCHEMA.md), and
  [understanding specification](docs/UNDERSTANDING_DATA_SPECIFICATION.md).
- [Phase 5B quality](docs/CODING_DATA_QUALITY_SPECIFICATION.md),
  [licensing register](docs/DATA_SOURCE_LICENSING_REGISTER.md), and
  [tokenizer decision](docs/PRODUCTION_TOKENIZER_DECISION.md).
- [Phase 5B objectives](docs/CODING_TRAINING_OBJECTIVES.md),
  [evaluation specification](docs/CODING_EVALUATION_SPECIFICATION.md), and
  [baseline evaluation](docs/PHASE_5B_BASELINE_EVALUATION.md).

## Current operating rule

Experimental training is underway. Production-scale training still requires
owner review of data permissions, tokenizer policy, compute/storage, and the
training mixture. The project has not established commercial data rights or
production coding capability, and makes no benchmark or commercial-readiness
claim here.

## Training pipeline

Create a reproducible architecture config for a target parameter count. The
generator selects a compatible width, depth, attention layout, and feed-forward
width, then prints the exact calculated count:

```powershell
python scripts/create_model_config.py --target 100M --output configs/model/modern_100m_ctx1024.json
python scripts/create_model_config.py --target 300M --output configs/model/modern_300m_ctx1024.json
python scripts/create_model_config.py --target 1B --output configs/model/modern_1b_ctx1024.json
```

Create an isolated environment, install a PyTorch build matching the machine
from the [official selector](https://pytorch.org/get-started/locally/), then
install the remaining training dependencies:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
# Install the selected PyTorch command from the official selector above.
.venv\Scripts\python.exe -m pip install -r requirements-training.txt
```

Pass a custom dataset directory and tokenizer to the trainer. The directory
must contain `train.jsonl`; `validation.jsonl` is optional. Each JSONL line can
be an instruction pair (`prompt` and `response`) or a plain-text record (`text`):

```json
{"prompt":"Write a function that adds two numbers.","response":"def add(a, b): return a + b"}
{"text":"def multiply(a, b): return a * b"}
```

Checkpoint resume, validation, and loss logging are built into
`scripts/train_modern.py`:

```powershell
.venv\Scripts\python.exe scripts\train_modern.py `
  --config configs\model\modern_300m_ctx1024.json `
  --dataset-dir path\to\your-dataset `
  --tokenizer configs\tokenizer\phase9_byte_level_bpe_32k_v3 `
  --run-id my-coding-run --steps 1000
```

Resume a run with `--resume path\to\checkpoint_step_*.pt`. Select architecture
and training settings for the available hardware; a 1B config does not imply
that it will fit or train well on every GPU. Model weights, datasets, token
caches, and run outputs are excluded from Git by `.gitignore`.
