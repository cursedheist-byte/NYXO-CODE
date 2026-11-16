# Phase 7 — Cycle 17 Report (extended SFT on the cycle-15 mixture)

Date: 2026-11-15
Model: 29,676,544-parameter decoder-only (8L/8H/hidden 512/FFN 2,048/ctx 512, tied embeddings)
Tokenizer: `phase7-8k-v1` (vocab 8,192, BOS 2, EOS 3, PAD 0)
Dataset: `nyxo-code-python-corpus-v11`, id `fafc3c9a670d962f605c6bb9ad5b4674`
Reference best: cycle 15 (`0fa9f6fb…`, SFT step 3,000, val 1.258183)

## Objective

Cycle 16 showed that raising continuation share hurt the instruction-templated
benchmark. Cycle 17 returned to the cycle-15 mixture (instruction 0.55,
continuation 0.15, task 0.20) and tested one variable only: length of the SFT
curve. Cycle-15 validation was still descending at step 3,000, so this run
targeted 4,500 steps from the same cycle-15 pretrain best.

## Training

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle17-29m-sft-v11-2e4df3db2f95` |
| Init | cycle-15 pretrain best step 30,000 (weights only) |
| Steps | 4,500 |
| LR / warmup | 2.5e-4 / 150 |
| Mixture | instruction 0.55, continuation 0.15, task 0.20 |
| Validation interval | 250 |
| Duration | 343.4 s (first segment) + 1,163.36 s (resumed segment) |

The first launch stopped at step 1,000 with `validation_plateau`: the trainer's
default patience of 3 fired because a 4,500-step schedule keeps LR about twice
as high at step 1,000 as the cycle-15 1,500-step schedule did, so validation was
still rising (1.328267 → 1.335236 → 1.338531 → 1.329042). The run was resumed
from `checkpoint_step_00001000.pt` with `--resume-best 1.3282666716611746` and
`--patience 200`, and the watchdog now passes the same patience.

| Validation step | Validation loss | Instruction val loss | Mean probe tokens |
| --- | --- | --- | --- |
| 250 | 1.328267 | 1.006794 | 64.0 |
| 750 | 1.338531 | 0.992786 | 58.88 |
| 1,250 | 1.316098 | 0.970485 | 58.38 |
| 1,750 | 1.299775 | 0.951550 | 59.5 |
| 2,250 | 1.299271 | 0.937432 | 59.88 |
| 2,500 | 1.287849 | 0.931190 | 64.0 |
| 2,750 | 1.280974 | 0.925654 | 64.0 |
| 3,000 | 1.271738 | 0.918008 | 61.38 |
| 3,250 | 1.268798 | 0.911820 | 57.0 |
| 3,750 | 1.258899 | 0.901004 | 59.0 |
| 4,000 | 1.254836 | 0.896909 | 60.62 |
| 4,250 | 1.252158 | 0.893665 | 60.0 |
| 4,500 | **1.250435** | **0.892037** | 57.5 |

Probes stayed at non-empty 1.0 and immediate EOS 0.0 throughout.
Best checkpoint SHA-256: `f5dfeca003e40a70499d15ff956462c92eb9c0653546876ff038037289d5ac81`
(`checkpoint_best_step_00004500.pt`).

## Functional evaluation (WSL2 sandbox, greedy, repetition penalty 1.1)

### Frozen 39-task benchmark

| Metric | Cycle 15 | Cycle 16 | Cycle 17 |
| --- | --- | --- | --- |
| Non-empty | 39 / 39 | 39 / 39 | 39 / 39 |
| Substantive | 39 / 39 | 38 / 39 | 38 / 39 |
| Syntax | 37 / 39 (94.87%) | 37 / 39 (94.87%) | 37 / 39 (94.87%) |
| Repetition-free | 34 / 39 | 32 / 39 | 32 / 39 (82.05%) |
| Contained-name | 1 / 39 | 1 / 39 | 0 / 39 |
| Immediate EOS | 0 / 39 | 0 / 39 | 0 / 39 |
| Mean output | 49.49 tokens | 52.38 tokens | 56.56 tokens |
| Mean EOS probability | — | — | 0.0084 |
| **Functional pass** | **5 / 39 (12.82%)** | **3 / 39 (7.69%)** | **4 / 39 (10.26%)** |

Passed (cycle 17): `py-algo-001`, `py-cond-002`, `py-nl-001`, `py-rec-001`.
Gained relative to cycle 15: `py-cond-002`. Lost: `py-basic-001`,
`py-list-003`. Failure stages are unchanged in shape: the large majority reach
the test stage and fail on logic; name resolution remains at 0 contained names.

Outputs: `docs/evaluation/phase7_python_benchmark_v11_cycle17_pen1p1.json` and
`_functional.json`.

### 302-task held-out development split (visible only)

| Subset | Cycle 15 | Cycle 16 | Cycle 17 |
| --- | --- | --- | --- |
| Authored | 6 / 48 | 3 / 48 | 5 / 48 |
| HumanEval | 6 / 164 | 4 / 164 | 6 / 164 |
| MBPP | 1 / 90 | 2 / 90 | 1 / 90 |
| **Overall** | **13 / 302 (4.30%)** | **9 / 302 (2.98%)** | **12 / 302 (3.97%)** |
| Name-agnostic | 14 / 302 (4.64%) | 9 / 302 (2.98%) | 12 / 302 (3.97%) |
| Syntax | 89.74% | 90.07% | **92.72%** |

Output: `docs/evaluation/phase7_python_heldout_v1_cycle17_pen1p1.json`.

## Capability read-out

- Cycle 17 is the best model yet on surface quality: highest held-out syntax
  rate (92.72%), highest instruction-validation score (0.892037), lowest
  validation loss of any cycle (1.250435), and the lowest mean EOS probability
  (0.0084).
- It is still below cycle 15 on both functional measures: benchmark 4 vs 5 of
  39, held-out 12 vs 13 of 302. The two extra SFT epochs improved fluency, not
  problem-solving, and cost two benchmark tasks while gaining one.
- This is the third consecutive cycle where validation loss and functional pass
  rate move in opposite directions (16 regressed on both; 17 improved loss and
  syntax while functional stayed flat-to-down). SFT validation loss on this
  corpus is no longer a promotion signal; only sandboxed functional evaluation
  is.
- The dominant structural failure is still name resolution: 0 of 39 benchmark
  tasks produced the required function name, so the tests fail at import before
  exercising any logic.

## Decision

Cycle 17 is not promoted. Cycle 15's SFT best (`0fa9f6fb…`) remains the best
overall checkpoint: 5/39 benchmark and 13/302 held-out (14/302 name-agnostic).

The measured blocker is now the data, not the schedule: 1,804 of 3,624 verified
task pairs in corpus v11 never state the function name, so the model is trained
to solve tasks without being told what to name the answer. Cycle 18 therefore
trains on corpus v12 (`7a8b6f2f4472b74bbb292219244b2e63`), which rewrites 1,750
of those instructions to name the function taken from the pair's own
sandbox-verified solution, with every response byte, provenance record, held-out
task and benchmark task unchanged. Cycle 18 keeps the cycle-17 schedule shape
(3,000 steps, LR 2.5e-4, mixture 0.55/0.15/0.20) from the cycle-15 pretrain best,
so the dataset change is the only variable.

Note: the first v12 build allowed one rewritten record
(`pyv5-mbpp:493:named`) to total 513 tokens with BOS/EOS, which the trainer
rejected on load. The builder now reverts any rewrite that would exceed 512
tokens to its v11 prompt; the rebuilt corpus has max length 510 and the trainer
starts cleanly.
