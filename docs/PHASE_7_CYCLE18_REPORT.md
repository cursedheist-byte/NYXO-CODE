# Phase 7 — Cycle 18 Report (exact-name prompts, corpus v12)

Date: 2026-11-16
Model: 29,676,544-parameter decoder-only (8L/8H/hidden 512/FFN 2,048/ctx 512, tied embeddings)
Tokenizer: `phase7-8k-v1` (vocab 8,192, BOS 2, EOS 3, PAD 0)
Dataset: `nyxo-code-python-corpus-v12`, id `7a8b6f2f4472b74bbb292219244b2e63`
Reference best: cycle 15 (`0fa9f6fb…`, SFT step 3,000, val 1.258183); cycle 17 (`f5dfeca0…`)

## Objective

The dominant measured failure before this cycle was name resolution: 0 of 39
frozen-benchmark tasks produced the required function name, and most test-stage
failures were import-time `NameError`s. In corpus v11 only 1,820 of 3,624
verified task pairs stated the function name; the other 1,804 were MBPP-style
"Write a python function to …" rows.

Cycle 18 tested one hypothesis: if training instructions name the function taken
from the pair's own sandbox-verified solution, the model will learn to emit it
and the functional pass rate will rise. Every other variable was held at the
cycle-17 shape (3,000 steps, LR 2.5e-4, warmup 150, mixture instruction 0.55 /
continuation 0.15 / task 0.20, init cycle-15 pretrain best step 30,000).

## Dataset change

| Field | v11 | v12 |
| --- | --- | --- |
| Records | 138,062 | 138,062 |
| Train tokens | 28,413,102 | 28,428,379 |
| Task pairs with name in prompt | 1,820 | 3,570 |
| Prompts rewritten | — | 1,750 |
| Pairs with no `def` in response | 22 | 22 |
| Pattern misses | — | 31 |
| Length-overflow rewrites reverted | — | 1 |

Only the `### Instruction:` line of nameless verified task pairs changed. The
response bytes, sha256 provenance, validation/dev files, benchmark tasks and
held-out tasks were untouched. The one rewrite that would have exceeded the
512-token context (`pyv5-mbpp:493:named`, 513 with BOS/EOS) was reverted to its
v11 prompt; the rebuilt corpus has max length 510 (`bad_special_or_len = 0`
across all 138,062 records).

Dataset id changed from `5e441a0743fbf8d4198aec0131a624d2` (first, invalid build)
to `7a8b6f2f4472b74bbb292219244b2e63` (validated build).

## Training

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle18-29m-sft-v12-183f2bda2529` |
| Init | cycle-15 pretrain best step 30,000 (weights only) |
| Steps | 3,000 |
| LR / warmup | 2.5e-4 / 150 |
| Mixture | instruction 0.55, continuation 0.15, task 0.20 |
| Tokens seen | 11,821,578 |
| Elapsed | 968.75 s |
| Best validation | **1.263002** (instruction val **0.910916**) at step 3,000 |
| Checkpoint SHA-256 | `b27d054fd9af166d62dc94aad7841ef30350d8ca5d2139b14f53898152050f41` |

| Validation step | Validation loss | Instruction val loss |
| --- | --- | --- |
| 250 | 1.327498 | 1.004707 |
| 500 | 1.331101 | 0.997024 |
| 750 | 1.333252 | 0.987068 |
| 1,000 | 1.321275 | 0.974983 |
| 1,250 | 1.312902 | 0.964324 |
| 1,500 | 1.296265 | 0.951783 |
| 1,750 | 1.298187 | 0.944654 |
| 2,000 | 1.282999 | 0.932924 |
| 2,250 | 1.277821 | 0.926895 |
| 2,500 | 1.270247 | 0.918207 |
| 2,750 | 1.265927 | 0.913633 |
| 3,000 | **1.263002** | **0.910916** |

Every validation beat the cycle-17 value at the same step (by 0.004–0.018), so
the name-injected corpus is easier to model. Probes stayed at non-empty 1.0 and
immediate EOS 0.0.

## Functional evaluation (WSL2 sandbox, greedy, repetition penalty 1.1)

### Frozen 39-task benchmark

| Metric | Cycle 15 | Cycle 17 | Cycle 18 |
| --- | --- | --- | --- |
| Non-empty | 39 / 39 | 39 / 39 | 39 / 39 |
| Substantive | 39 / 39 | 38 / 39 | 37 / 39 |
| Syntax | 37 / 39 (94.87%) | 37 / 39 (94.87%) | 34 / 39 (**87.18%**) |
| Repetition-free | 34 / 39 | 32 / 39 | 32 / 39 (82.05%) |
| Contained-name | 1 / 39 | 0 / 39 | **0 / 39** |
| Immediate EOS | 0 / 39 | 0 / 39 | 0 / 39 |
| Mean output | 49.49 tokens | 56.56 tokens | 61.36 tokens |
| **Functional pass** | **5 / 39 (12.82%)** | **4 / 39 (10.26%)** | **1 / 39 (2.56%)** |

Passed: `py-algo-001` only (cycle 15 also passed `py-basic-001`, `py-list-003`,
`py-nl-001`, `py-rec-001`). Failure stages: test 31, parse 5, exec 2.

Checkpoint sweep (same predictions protocol, sandbox-tested):

| Checkpoint | Syntax | Functional |
| --- | --- | --- |
| step 1,500 | 92.31% | 0 / 39 |
| step 2,500 | 89.74% | 3 / 39 (7.69%) — `py-algo-001`, `py-nl-001`, `py-rec-001` |
| step 3,000 | 87.18% | 1 / 39 (2.56%) — `py-algo-001` |

Outputs: `phase7_python_benchmark_v12_cycle18_pen1p1.json` / `_functional.json`,
`phase7_python_benchmark_v12_cycle18_mid_pen1p1.json` (steps 1,500 and 2,500).

### 302-task held-out development split (visible only)

| Subset | Cycle 15 | Cycle 17 | Cycle 18 |
| --- | --- | --- | --- |
| Authored | 6 / 48 | 5 / 48 | 4 / 48 |
| HumanEval | 6 / 164 | 6 / 164 | 7 / 164 |
| MBPP | 1 / 90 | 1 / 90 | **0 / 90** |
| **Overall** | **13 / 302 (4.30%)** | **12 / 302 (3.97%)** | **11 / 302 (3.64%)** |
| Name-agnostic | 14 / 302 (4.64%) | 12 / 302 (3.97%) | 13 / 302 (4.30%) |
| Syntax | 89.74% | 92.72% | 89.40% |

Output: `docs/evaluation/phase7_python_heldout_v1_cycle18_pen1p1.json`.

## Capability read-out

- The name hypothesis is falsified in its current form. Even with 1,750
  prompts that state the name, contained-name adherence on the benchmark stayed
  at 0/39, and the tasks that state a name directly still failed:
  `py-refactor-001` asked for `def check(...)` and the model emitted
  `def check_value(...)`; `py-basic-003` and `py-nl-003` emitted no function at
  all.
- Where the name was right, the logic was still wrong: `py-basic-001` produced
  `def subtract(a, b): return a * b` (cycle 15 produced `a - b`). Naming is not
  the binding constraint at this scale; semantics is.
- The rewrite made the model measurably worse: syntax 94.87% → 87.18%,
  benchmark functional 5 → 1 of 39, authored held-out 6 → 4 of 48, MBPP held-out
  1 → 0 of 90. It did improve HumanEval held-out 6 → 7 of 164, which is the one
  split whose prompts are raw completions and untouched by the rewrite.
- Validation loss fell for twelve consecutive validations and reached the
  second-lowest value of any cycle, while functional results hit a new low. This
  is now the fourth cycle in which loss, syntax and functional pass diverge.
- Step 2,500 was the functional peak (3/39) while step 3,000 had the best
  validation loss. Late SFT steps can trade logic for template fluency.

## Decision

Cycle 18 is not promoted. Cycle 15 (`0fa9f6fb…`) remains the best overall
checkpoint: 5/39 benchmark, 13/302 held-out strict (14/302 name-agnostic).

Three conclusions for the next cycle:

1. Do not rewrite prompts again. The intervention changed the surface
   distribution and degraded syntax without teaching general name adherence;
   corpus v11 stays the training base.
2. Checkpoint selection must be functional at several steps. Step 2,500 and
   step 3,000 differed by 2 tasks on the benchmark with identical decoding.
3. The remaining failure is semantic: 31 of 34 failures run and then return the
   wrong answer, with names now often correct. The next data lever is verified
   correct code per problem (execution-verified alternatives and broader
   licensed task pairs), not instruction phrasing.
