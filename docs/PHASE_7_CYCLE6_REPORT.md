# Phase 7 — Python Specialization Cycle 6 Report

Date: 2026-11-10
Model: 29,676,544 parameters, 8K byte-level BPE, context 512
Run: `phase7-python-ift-v7-verified-tasks-6db541e923ed`
Best checkpoint: `checkpoint_best_step_00010000.pt`, SHA-256 `b293b94a05ae2f3e`

## Purpose

Cycle 6 tested one hypothesis: if the fine-tuning mixture contains a substantial
share of execution-verified short task→solution pairs, functional Python
performance should improve on held-out tasks. The training data was
`nyxo-code-python-corpus-v5` (corpus v4 plus 871 verified MBPP train pairs).

## Data

| Item | Count | Notes |
|---|---|---|
| Corpus v5 train records | 115,765 | 24,249,071 tokens |
| Instruction pool | 46,271 | repository/docstring instruction→code |
| Task-pair pool | 871 | MBPP ids 11–510, 601–974, each solution passed its tests in the WSL2 sandbox |
| Code pool | 68,623 | licensed repository units, unmasked pretraining replay |
| Continuation pool | 0 | still empty in v5 |
| Validation records | 3,689 | unchanged from v4 (instruction loss stays comparable) |
| Dev split | 254 | MBPP 511–600 (90, CC-BY-4.0) + HumanEval (164, MIT); never trained |

MBPP source commit `0eebfd403ba438bfd14cb70b9b24a7745c997083`, HumanEval commit
`b9453e8f1865df0a0057a1383767caa400acfbcf`; verification results in
`studio/workspace/external/verified_tasks_results.json` (872/874 MBPP train,
90/90 MBPP dev, 164/164 HumanEval canonical solutions passed). Benchmark
decontamination used 4-word-shingle Jaccard ≥ 0.6 on instruction text; zero
records were dropped and the maximum observed similarity was 0.31.

## Training

Resumed from IFT v6 best (`e64ddcf4062f9deb`) with optimizer state and scheduler
catch-up, steps 7,000 → 10,000 (3,000 new), batch 16, learning rate 2e-4,
warmup 150, gradient clip 1.0, shares instruction 0.6 / task pairs 0.2 / code
0.2. Tokens seen 43,379,022; elapsed 765.3 s. Instruction validation loss
1.0251 → **1.010286** at step 10,000; total validation loss 1.421184.

## Benchmark results (39 tasks, frozen suite, penalty 1.1)

| Metric | Value |
|---|---|
| Non-empty | 100.00% |
| Substantive (>1 line) | 94.87% |
| Python syntax valid | 87.18% (34/39) |
| Expected solution contained / exact | 0.00% |
| Immediate EOS | 0.00% |
| Mean completion tokens | 49.74 |
| Functional pass | **4/39 (10.26%)** |

Functional failure stages: test 27, exec 3, parse 5. Passing tasks:
`py-arith-001`, `py-list-003`, `py-algo-001`, `py-debug-002`.

This is the same functional count as IFT v5 (4/39) and lower syntax than IFT v6
(92.31%). Adding 871 verified task pairs at a 20% share produced no measurable
functional gain on the benchmark.

## Functional development split (254 held-out tasks)

| Mode | Non-empty | Syntax | Functional |
|---|---|---|---|
| MBPP instruction (strict) | 90/90 | 97.2% overall | 0/90 |
| MBPP instruction (name-agnostic) | 90/90 | — | 0/70 aliased candidates |
| HumanEval canonical completion | 3/164 (161 zero-token EOS) | ~1.8% | 0/164 |
| HumanEval wrapped in trained template | 164/164 | 67.07% | **3/164 (1.83%)** |

Name-agnostic MBPP pairs a single generated top-level function to the name the
tests call, so naming cannot be the reason for failure there. All 70 aliased
MBPP tasks still failed: 30 AssertionError, 33 TypeError (wrong arity or types),
4 NameError for undefined locals, 2 RecursionError, 1 IndexError. The
implementations are syntactically plausible but semantically wrong.
Execution evidence: `docs/evaluation/phase7_python_dev_v7_mbpp_alias_execution.json`.

## Findings

1. **Canonical completion mode was broken by format, not knowledge.** 161 of
   164 HumanEval prompts produced EOS as the first token because the raw code
   prompt is outside the instruction distribution; the continuation pool was
   empty. Wrapping the same prompts in the trained template restored generation
   (164/164 non-empty, 67.07% syntax) and produced 3 functional passes.
2. **Verified short tasks did not transfer.** At a 20% share the model learned
   the response shape but not the solutions: 0/70 MBPP dev tasks pass even with
   naming removed, and benchmark functional pass stayed at 4/39.
3. **Explicit function names are ignored.** Several benchmark tasks state the
   required name in the instruction and still fail with NameError (`subtract`,
   `power`, `read_lines`, `write_lines`, `greet`, `fetch_delay`, `parse_int`).
   The instruction pool rarely pairs a named request with the matching `def`
   name, so the model invents a name.
4. **Task-pair oversampling.** 43.4M fine-tuning tokens at a 20% task-pair share
   is roughly 180 epochs over 871 short records. More repetition of the same
   verified tasks is not the missing ingredient.

## Decision

Two levers are now measured and targeted:

- **Continuation data (new corpus v6):** 7,625 prompt-masked raw-prefix
  records derived from 425 verified MBPP train solutions and 7,200 licensed
  function/class units. This matches the completion-mode inference template.
- **Name-adherence data (new corpus v7):** 3,442 generated instruction
  variants that state the exact function name and signature (2,647 from
  licensed single-function units, 795 from verified MBPP pairs), marked
  `origin=generated_from_sourced` and decontaminated against the benchmark.

Cycle 7 trains on corpus v7 with shares instruction 0.5 / continuation 0.2 /
task pairs 0.2 / code 0.1 and is evaluated on the benchmark plus both dev modes.
No production-readiness claim is made: the best measured benchmark functional
pass rate remains 4/39 (10.26%).

## Artifacts

- Corpus v5: `studio/workspace/datasets/nyxo-code-python-corpus-v5`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v7_ift_step10000_pen1p1.json`
- Benchmark functional: `docs/evaluation/phase7_python_benchmark_v7_ift_step10000_functional.json`
- Dev strict: `docs/evaluation/phase7_python_dev_v7_step10000.json`
- Dev name-agnostic: `docs/evaluation/phase7_python_dev_v7_step10000_name_agnostic.json`
- Dev HumanEval-instruct: `docs/evaluation/phase7_python_dev_v7_he_instruct_only.json`

All prior checkpoints, datasets, tokenizer artifacts and reports are preserved.
