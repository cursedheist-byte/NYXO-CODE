# Phase 7 — Cycle 15 Report (29.7M token-budget extension, corpus v11)

Date: 2026-11-15
Model: 29,676,544-parameter decoder-only (8L/8H/hidden 512/FFN 2,048/ctx 512, tied embeddings)
Tokenizer: `phase7-8k-v1` (vocab 8,192, BOS 2, EOS 3, PAD 0)
Dataset: `nyxo-code-python-corpus-v11`, id `fafc3c9a670d962f605c6bb9ad5b4674`
Records: 138,062 (validation 3,689) — pools: code 68,623 / instruction 48,918 / continuation 16,897 / task pairs 3,624
Objective: prompt-masked response-only cross-entropy, one EOS per record

## Objective

Cycle 15 tested the token-budget lever: whether a further 30,000 pretraining steps
(plus a longer SFT schedule) on the same corpus improves held-out validation loss and,
more importantly, functional Python pass rates. No capacity change; the 64.7M route
remains closed.

## Training

### Stage 1 — pretraining extension

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle15-29m-pretrain-ext-f813e2e43065` |
| Steps attempted | 30,000 |
| Batch × context | 16 × 512 |
| Learning rate | 2.5e-4 constant after 300-step warmup |
| Mixture | instruction 0.15, continuation 0, task 0 |
| Validation interval | 2,500 |
| Reached before interruption | 17,500 (host shutdown, Kernel-Power 109) |

Validation loss fell 1.362358 (2,500) → 1.312470 (17,500).

### Stage 2 — resumed pretraining

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle15-29m-pretrain-resume2-d6b8d8557b42` |
| Resume from | best step 17,500 (`--resume`, optimizer + scheduler state) |
| Steps | 17,500 → 30,000 |
| Tokens seen in run | 80,540,899 |
| Best validation | **1.258258** at step 30,000 (instruction val 0.936611) |

Validation: 20,000 → 1.290775, 22,500 → 1.281666, 25,000 → 1.268892, 27,500 → 1.259321, 30,000 → 1.258258.
Best checkpoint SHA-256: `20ddf664e614eb39e396b78a85019b2aa0c57259835a5f763523d91042acebef`.

### Stage 3 — SFT, 1,500 steps

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle15-29m-sft-v11-20261114234733-5dec9ad42dba` |
| Init | pretrain best step 30,000 (weights only) |
| LR / warmup | 2.5e-4 / 150 |
| Mixture | instruction 0.55, continuation 0.15, task 0.20 |
| Tokens seen | 5,857,840 |
| Final validation | 1.274563 (step 1,500) |

Best checkpoint SHA-256: `ae702d79fa3618e81b61794c04fcee40abebbb5f988a72df5b638e38a41e87ea`.

### Stage 4 — SFT extension to 3,000 steps

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd` |
| Resume from | step 1,500 (`--resume`) |
| Tokens seen | 11,723,575 |
| Validation | 1,750 → 1.289074, 2,000 → 1.275542, 2,250 → 1.272363, 2,500 → 1.264254, 2,750 → 1.262995, 3,000 → **1.258183** (instruction val 0.913322) |
| Probes | non-empty 1.0, immediate EOS 0.0, mean 60.5 tokens |
| Elapsed | 535.28 s |
| Best checkpoint SHA-256 | `0fa9f6fb0bf774f456596ae1a2feb170d208d4523aa69346421626a390be51e0` |

Resume-best was carried as 1.312470 from stage 1, so stage 3/4 best files record the true minima.

## Functional evaluation (WSL2 sandbox, greedy, repetition penalty 1.1)

Sandbox: Ubuntu-24.04, Python 3.12.3, user `nobody`, private network namespace, `/mnt`
masked, 512 MB address space, 12 s per task. No generated code ran on Windows.

### Frozen 39-task benchmark

| Metric | Result |
| --- | --- |
| Non-empty | 39 / 39 = 100% |
| Syntax (`ast.parse`) | 37 / 39 = 94.87% |
| Contained-name | 1 / 39 = 2.56% |
| Immediate EOS | 0 / 39 = 0% |
| Mean output | 49.49 tokens |
| **Functional pass** | **5 / 39 = 12.82%** |
| Failure stages | test 29, exec 3, parse 2 |

Passed: `py-basic-001`, `py-list-003`, `py-rec-001`, `py-algo-001`, `py-nl-001`.

Outputs: `docs/evaluation/phase7_python_benchmark_v11_cycle15_pen1p1.json`,
`docs/evaluation/phase7_python_benchmark_v11_cycle15_pen1p1_functional.json`.

### 302-task held-out development split (visible only)

| Subset | Passed | Rate |
| --- | --- | --- |
| Authored | 6 / 48 | 12.50% |
| HumanEval | 6 / 164 | 3.66% |
| MBPP | 1 / 90 | 1.11% |
| **Overall** | **13 / 302 = 4.30%** | |
| Name-agnostic | 14 / 302 = 4.64% | |
| Alias-bound | 1 / 67 candidates | |
| Syntax | 89.74% | |

Output: `docs/evaluation/phase7_python_heldout_v1_cycle15_pen1p1.json`.
The 20 hidden tasks were not run and remain reserved for final mastery.

## Comparison

| Cycle | Model | Pretrain val | SFT val | Benchmark functional | Held-out 302 |
| --- | --- | --- | --- | --- | --- |
| 7 | 29.7M | — | — | 4 / 39 (10.26%) | — |
| 11 | 29.7M | — | — | — | 11 / 302 (3.64%) |
| 13 | 64.7M | — | — | 0–1 / 39 | 1 / 302 |
| 14 | 29.7M | 1.263993 | 1.262342 | 3 / 39 (7.69%) | 12 / 302 (3.97%) |
| **15** | **29.7M** | **1.258258** | **1.258183** | **5 / 39 (12.82%)** | **13 / 302 (4.30%)** |

Cycle 15 is the best 29.7M result on both functional measures and the lowest
validation loss of any cycle so far. The gain is small in absolute terms
(+2 benchmark tasks, +1 held-out task) and well inside the noise band for
302 tasks, but it is the first cycle where the token-budget route moves both
measures in the same direction.

## Failure analysis

- 29 of 34 failures reach the test stage: code parses, imports and runs, but the
  behaviour is wrong. These are semantic errors, not formatting errors.
- 2 failures are parse errors (`py-algo-002`, `py-test-001`).
- 3 failures are execution errors (name resolution / runtime exceptions).
- Name resolution remains the dominant structural error class on the benchmark:
  models emit a differently named helper than the test imports. Alias binding
  recovers only 1 of 67 MBPP candidates, so MBPP-style prompts without a stated
  function name stay near 1%.
- Authored tasks (12.5%) remain far above HumanEval raw completion (3.66%); the
  instruction template helps more than free-form continuation.
- `py-basic-001`, `py-list-003`, `py-rec-001`, `py-algo-001`, `py-nl-001` pass —
  short, fully specified, single-function tasks.

## Resource state

- 38 superseded cycle-15 intermediate checkpoints removed (13.54 GB), keeping the
  global-best and final checkpoint of every cycle-15 run. No dataset, report or
  evaluation output was deleted; no best checkpoint was overwritten.
- Free disk after the prune: 19 GB. GPU: RTX 5070 12,227 MiB, ~0.9 GB idle.
- Training ran entirely on the local host GPU; no external compute was purchased.

## Decision

Cycle 15 confirms the token-budget direction but at a slope too shallow to close
the gap to mastery (5/39, 13/302). Cycle 16 therefore keeps the 29.7M model and
changes two things at once, on the evidence above:

1. A further 15,000 pretraining steps at a lower LR (1.2e-4) from the cycle-15
   pretrain best, to continue the loss curve without restarting the schedule.
2. An SFT mixture shifted toward continuation and verified task pairs
   (instruction 0.50, continuation 0.25, task 0.20) to attack the semantic and
   name-resolution failures that dominate the benchmark.

Cycle 15's checkpoint is retained as the current best overall
(`0fa9f6fb…`, SFT step 3,000) and will be the reference for cycle-16 comparison.
