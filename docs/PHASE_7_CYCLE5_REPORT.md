# Phase 7 — Python Specialization Cycle 5 Report

Date: 2026-11-09
Scope: corpus v4 pretraining, instruction fine-tuning v4, and two controlled
instruction extensions (v5, v6) on the RTX 5070 host.
Capability results: `docs/evaluation/PHASE_7_PYTHON_CAPABILITY_REPORT.md`

## Outcome summary

| Gate | Result |
|---|---|
| Python-only corpus v4 built, licensed, validated | complete (114,894 train / 3,689 validation records) |
| 29M model pretrained from scratch | complete, 12,000 steps, 31.9M tokens |
| Instruction fine-tuning | complete, 3,000 steps + 2,000 + 2,000 extension steps |
| Independent benchmark v2 | measured at every stage |
| Isolated functional evaluation | installed (WSL2), control run 39/39, model runs measured |
| Syntax target ≥ 90% | **met** at v6 (92.31%) |
| Non-empty target ≥ 95% | **met** (100%) |
| Functional target ≥ 70% | **not met** (best 4/39 = 10.26%) |
| Instruction adherence target ≥ 85% | **not met** (2.56% strict expected-solution match) |

The cycle produced a model that reliably emits non-empty, syntactically valid
Python in the instruction template with zero immediate-EOS failures, but it does
not solve task specifications. The functional pass rate rose from 1/39
(pretrain) to 3–4/39 (IFT) and then plateaued while syntax and validation loss
kept improving.

## Hardware and throughput

- GPU: NVIDIA GeForce RTX 5070, 12,227 MiB VRAM, Windows WDDM.
- Model: 29,676,544 parameters, 8 layers, 8 heads, hidden 512, FFN 2048,
  context 512, tied embeddings, dropout 0.1.
- Tokenizer: `phase7_byte_level_bpe_8k_v1`, vocab 8,192.
- Measured: 0.27–0.34 s per optimizer step at batch 16 after the VRAM fix,
  peak allocated VRAM 6.12 GB, peak reserved ~6.4 GB.
- Disk: 7.6 GB free at the end of the cycle with all run artifacts preserved.

### VRAM spill incident and fix

The first pretraining attempt slowed from 0.4 s to 6 s per step with 99% GPU
utilisation at ~48 W. Cause: the CUDA caching allocator held tensors for every
batch width, fragmentation pushed the process into WDDM shared memory over PCIe
(10.9 GB dedicated + 738 MB shared of 12.2 GB). Fixes applied in
`scripts/train_python_specialization.py`:

- pad batch width up to 64-token buckets (`BUCKET_TOKENS = 64`);
- `torch.cuda.empty_cache()` after validation/probe;
- `garbage_collection_threshold: 0.75` (expandable segments are unsupported on
  Windows in torch 2.11.0+cu128);
- hard allocator cap via `--vram-fraction 0.7`.

After the fix: 0.27–0.34 s/step, ~190 W, 6.1 GB used, negligible spill. The
original run was killed at ~5,860 steps and resumed from its step-5,500 best
checkpoint with optimizer state and scheduler catch-up.

## Data

`studio/workspace/datasets/nyxo-code-python-corpus-v4` — approved for training,
dataset id `6f037ef806dc2831e255fe1f9aef8886`.

| Artifact | Records | Tokens | SHA-256 |
|---|---|---|---|
| `train.jsonl` | 114,894 | 24,160,746 | `f36114d5a0810956…` |
| `validation.jsonl` | 3,689 | 819,304 | `f00ffbaa452a290f…` |

Pools: instruction 46,271; code 68,623; continuation 0. External sources and
licenses are recorded in the manifest: Magicoder-OSS-Instruct-75K (MIT, commit
`5f839b1f…`), CodeFeedback-Filtered-Instruction (Apache-2.0, commit
`a08c213a…`), APPS train split (MIT, commit `21e74ddf…`), plus permissively
licensed repository units (Django, NumPy, pandas, pydantic, CPython,
scikit-learn, Flask, requests, pytest, black, httpx) and authored records.
Skipped-record counts and rejection reasons are in the manifest. Python-only;
no other language was introduced.

## Training stages

| Stage | Steps | Tokens seen | Elapsed | Peak VRAM | Best selection loss |
|---|---|---|---|---|---|
| Pretrain v4 (resume) | 5,500 → 12,000 | 31,896,579 | 1,648.8 s | 6.125 GB | 1.5694 val / 1.2916 instruction |
| IFT v4 (resume) | 750 → 3,000 | 12,629,979 | 771.3 s | 6.125 GB | 1.0999 instruction |
| IFT v5 | 3,000 → 5,000 | 22,653,721 | 571.8 s | 6.124 GB | 1.0478 instruction |
| IFT v6 | 5,000 → 7,000 | 31,903,251 | 549.1 s | 6.124 GB | 1.0251 instruction |

Configuration:

- Pretrain: LR 6e-4, linear decay, warmup 150, batch 16, 70% instruction /
  30% code, prompt masking for instruction records, one EOS at completion.
- IFT v4: resume from its own step-750 checkpoint, LR 2e-4, warmup 150,
  instruction share 0.7, code share 0.3.
- IFT v5: resume from v4 step 3,000, LR 1.5e-4, steps target 5,000, instruction
  share 0.99, code share 0.01.
- IFT v6: resume from v5 step 5,000, LR 2e-4, steps target 7,000, instruction
  share 0.85, code share 0.15, to restore syntax/continuation behaviour.
- Selection metric: instruction validation loss; checkpoints promoted on
  improvement > 0.002, patience 4.

Validation curves (instruction loss) improved monotonically in every stage:
1.2208 → 1.1956 → 1.1749 → 1.1537 → 1.1396 → 1.1254 → 1.1120 → 1.1047 → 1.0999
(v4); 1.0918 → 1.0720 → 1.0545 → 1.0478 (v5); 1.0497 → 1.0404 → 1.0296 →
1.0251 (v6).

## Evaluation

Full numbers and failure analysis: `docs/evaluation/PHASE_7_PYTHON_CAPABILITY_REPORT.md`.
Artifacts:

- `docs/evaluation/phase7_python_benchmark_v4_pretrain_step12000_pen1p0.json`
- `docs/evaluation/phase7_python_benchmark_v4_pretrain_step12000_pen1p1.json`
- `docs/evaluation/phase7_python_benchmark_v4_pretrain_step12000_functional.json`
- `docs/evaluation/phase7_python_benchmark_v4_ift_step3000_pen1p0.json`
- `docs/evaluation/phase7_python_benchmark_v4_ift_step3000_pen1p1.json`
- `docs/evaluation/phase7_python_benchmark_v4_ift_step3000_functional.json`
- `docs/evaluation/phase7_python_benchmark_v5_ift_step5000_pen1p1.json`
- `docs/evaluation/phase7_python_benchmark_v5_ift_step5000_functional.json`
- `docs/evaluation/phase7_python_benchmark_v6_ift_step7000_pen1p1.json`
- `docs/evaluation/phase7_python_benchmark_v6_ift_step7000_functional.json`
- Control: `docs/evaluation/phase7_python_benchmark_reference_functional.json`
  (expected solutions 39/39 in the same sandbox).

Headline measured values (39 tasks, greedy, penalty 1.1):

| Model | Non-empty | Syntax | Contained | Functional |
|---|---|---|---|---|
| Pretrain 12k | 100% | 84.62% | 0% | 1/39 (2.56%) |
| IFT v4 3k | 100% | 87.18% | 2.56% | 3/39 (7.69%) |
| IFT v5 5k | 100% | 84.62% | 2.56% | 4/39 (10.26%) |
| IFT v6 7k | 100% | **92.31%** | 2.56% | 3/39 (7.69%) |

## Functional sandbox

The earlier benchmark script reported functional accuracy as unavailable because
no isolated sandbox existed. This cycle added one:

- `scripts/python_sandbox_tests.py` — tests authored from benchmark prompts
  before evaluation, never derived from model output.
- `scripts/python_sandbox_runner.py` / `scripts/python_sandbox_harness.py` —
  per-task execution with stdout capture, expression wrapping, and name-agnostic
  fallbacks.
- `scripts/evaluate_python_functional.py` — writes the sandbox, launches it in
  WSL2 Ubuntu 24.04 as `nobody` with a private network namespace, `/mnt` masked
  by tmpfs, 512 MB address-space limit, 128-process limit, 2 MB file limit, and
  a 12 s per-task timeout. Generated code never runs on the Windows host.
- Control: authored expected solutions pass 39/39, proving the test harness is
  not the bottleneck.

## Resource inventory (preserved)

| Path | Size | Contents |
|---|---|---|
| `studio/workspace/runs/phase7-python-pretrain-v4-29m-b8cd4acc488b` | — | killed original pretrain, checkpoints preserved |
| `studio/workspace/runs/phase7-python-pretrain-v4-29m-resume-3376af2347e0` | — | completed pretrain, 17 checkpoints |
| `studio/workspace/runs/phase7-python-ift-v4-29m-144853dcb96a` | — | pre-suspend IFT, best step 750 |
| `studio/workspace/runs/phase7-python-ift-v4-29m-resume-0bcac8b10436` | 4.4 GB | completed IFT v4 |
| `studio/workspace/runs/phase7-python-ift-v5-29m-ext-8c85aefd8e5d` | 2.0 GB | IFT v5 extension |
| `studio/workspace/runs/phase7-python-ift-v6-29m-ext-e53c6a1a669c` | 1.7 GB | IFT v6 extension |

No historical checkpoint, dataset, tokenizer artifact, or report was deleted.
Disk free at cycle end: 7.6 GB (99% used). The next cycle must either free space
(only after confirming what is disposable) or use fewer checkpoint copies.

## Incidents

1. **VRAM spill** — diagnosed and fixed; see above. Cost: one killed pretrain
   attempt and a resume from step 5,500.
2. **Host suspend** — the first IFT run stopped at step 880 without an error
   after the machine was suspended for ~17.5 h. No `error.json` was written
   (forced termination). Resumed from `checkpoint_best_step_00000750.pt` with
   optimizer state; scheduler catch-up and RNG reseeding verified by the
   continuing loss curve.
3. **Log stall illusion** — at step 2,500 validation ran for several minutes
   while the log tail lagged; the process was alive and resumed normal steps.
   No action was needed.
4. **Bash quoting in sandbox tests** — early ad-hoc checks expanded `$` and
   `$(...)` inside WSL double quotes and produced false results. Sandbox checks
   now run from script files with single-quoted PowerShell commands; network
   namespace and mount masking were re-verified (`MNT_ENTRIES=0`, one interface).

## Decision and next actions

Instruction validation loss and syntax kept improving, but functional accuracy
plateaued at 3–4/39. The bottleneck is semantic alignment, not syntax or
decoding: the corpus lacks execution-verified short task→solution pairs, and
validation loss selects the best syntax model (v6) rather than the best
functional model (v5).

Next cycle (not started):

1. Acquire and license-screen execution-verified Python task datasets (MBPP,
   HumanEval train split, tested APPS subset), decontaminate prompts against the
   benchmark, and record provenance.
2. Build a functional development split and select checkpoints on it, not on
   instruction loss.
3. Fine-tune from the best existing checkpoint with the new mix; keep the same
   benchmark and sandbox for comparability.
4. If that plateaus too, evaluate a larger independently initialised
   configuration (e.g. 60M) as the capacity lever.

No production-readiness claim is made.
