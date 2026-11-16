# Phase 7 Cycle 8 Report — docstring continuations at high share

Date: 2026-11-10
Run: `phase7-python-ift-v9-continuation-docstring-bb05937b01ae`
Resumed from: cycle-7 `checkpoint_step_00001000.pt` (SHA-256 prefix `2690e5ab9b017cdd`)

## Objective

Cycle 7 showed that completion-mode prompts ending in a newline received EOS with
probability 0.98. Two explanations were possible: too little docstring-boundary
continuation data, or a template/tokenization mismatch. This cycle tested the
data explanation by adding 9,272 docstring-boundary continuations and raising the
continuation share to 0.45.

The tokenization explanation turned out to be the real cause (see the cycle-7
report); this cycle therefore also measures the cost of a continuation-heavy
mixture on instruction quality.

## Corpus v8

| Property | Value |
|---|---|
| Parent | corpus v7, carried forward byte-for-byte |
| Train records | 136,104 |
| Train tokens | 28,015,711 |
| Train sha256 | `f36fadd4e6d3ab9114ad824afbc0a3ac09e14d9ee4b18eaac578c7fe25f1323b` |
| Validation | unchanged, 3,689 records, sha256 `f00ffbaa452a290f…` |
| New docstring continuations | 9,272 |
| Total continuation pool | 16,897 |
| Pools | code 68,623 · instruction 48,918 · continuation 16,897 · task_pairs 1,666 |
| Benchmark contamination | 0 |
| Duplicate continuations dropped | 1,552 (plus 55 inherited duplicates, 249 too-short responses) |

Each new record comes from a sourced function whose first body statement is a
docstring and that has more body after it: prefix = signature + docstring +
newline, response = remaining indented body. The prefix shape matches a
HumanEval prompt.

## Run configuration

| Parameter | Value |
|---|---|
| Target steps | 3,500 (1,000 resumed + 2,500) |
| Completed steps | 3,000 |
| Batch size | 16 |
| Learning rate | 1.5e-4, warmup 150, linear decay reconstructed for 3,500 steps |
| Pool shares | instruction 0.35 / continuation 0.45 / task 0.10 / code 0.10 |
| Validation | every 500 steps, selection on instruction loss |
| Checkpoints | best 1500, 2000, 2500; step 2000, 3000 |
| VRAM | 6,144–7,620 MB reserved at fraction 0.7 |

Instruction validation loss: 1.049552 (1500), 1.036464 (2000), 1.022646 (2500).
Probe at each validation: non-empty 1.0, immediate EOS 0.0.

## Stop reason

Windows pagefile growth under memory pressure consumed the remaining system
drive space (5.2 GB free at stop). Training was stopped after step 3000 to avoid
another truncated checkpoint. All five checkpoints were verified loadable after
the stop; no run artifact was corrupted. No historical checkpoint, dataset,
tokenizer artifact, or report was deleted.

## Results — benchmark (39 tasks, greedy, penalty 1.1, BOS, completion prompts without trailing newline)

| Metric | Cycle 7 @1000 | Cycle 8 @2500 |
|---|---|---|
| Non-empty | 100% | 100% |
| Syntax valid | **94.87%** | 84.62% |
| Expected contained / exact | 0.00% / 0.00% | 0.00% / 0.00% |
| Repetition-free | 64.10% | 79.49% |
| Mean repeated-line rate | 6.77% | 3.42% |
| Mean completion tokens | 46.49 | 48.08 |
| **Functional pass** | **10.26%** (4/39) | **5.13%** (2/39) |
| Completion-mode tasks generating valid code | 3/3 | 3/3 |

Cycle 8 passes `py-cond-002` and `py-algo-001`; cycle 7 passes
`py-basic-002`, `py-rec-001`, `py-debug-002`, `py-nl-001`.

## Results — HumanEval dev (164 prompts, canonical completion, trailing newline stripped)

| Metric | Cycle 7 @1000 | Cycle 8 @2500 |
|---|---|---|
| Zero-token outputs | 0/164 | 0/164 |
| Non-empty | 100% | 100% |
| Mean completion tokens | 58.4 | 47.6 |
| Syntax valid | 82.93% | **88.41%** |
| Functional pass | 4/164 | 4/164 |
| Failure stages | 130 test, 28 parse, 2 timeout | 141 test, 19 parse |

Passing tasks: cycle 7 `HumanEval_23`, `_28`, `_31`, `_35`; cycle 8 `_22`,
`_23`, `_31`, `_35`.

## Interpretation

Raising continuation share to 0.45 improved completion-mode syntax by 5.5
points and cut parse failures from 28 to 19, but cost 10.3 points of
instruction-mode syntax and halved benchmark functional passes. Functional pass
on HumanEval was unchanged. The mixture trades instruction ability for
continuation formatting without creating new solving ability.

## Decision

- The current best checkpoint remains cycle 7 `checkpoint_best_step_00001000.pt`
  (94.87% benchmark syntax, 4/39 functional, 100% completion non-empty).
- Corpus v8 is retained; its docstring continuations are useful at a low share.
- Cycle 9 will resume cycle-7 step 1000 on corpus v8 with instruction 0.55 /
  continuation 0.20→0.15 / task_pairs 0.20 / code 0.10 and will add verified
  short-task data, because continuation formatting is no longer the bottleneck.
  The gating metric is benchmark functional pass above 4/39 without instruction
  syntax dropping below 94.87%.

## Artifacts

- Corpus v8: `studio/workspace/datasets/nyxo-code-python-corpus-v8`
- Run: `studio/workspace/runs/phase7-python-ift-v9-continuation-docstring-bb05937b01ae`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v9_ift_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v9_ift_pen1p1_functional.json`
- HumanEval canonical: `docs/evaluation/phase7_python_dev_v9_he_canonical_rstrip.json`
- Training log: `studio/workspace/cycle8_train.log`
