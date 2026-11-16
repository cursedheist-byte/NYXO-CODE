# Phase 7 — Cycle 19 Report (low-LR SFT, corpus v11)

Date: 2026-11-16
Model: 29,676,544-parameter decoder-only (8L/8H/hidden 512/FFN 2,048/ctx 512, tied embeddings)
Tokenizer: `phase7-8k-v1` (vocab 8,192, BOS 2, EOS 3, PAD 0)
Dataset: `nyxo-code-python-corpus-v11`, id `fafc3c9a670d962f605c6bb9ad5b4674`
Reference best: cycle 15 (`0fa9f6fb…`, SFT step 3,000, val 1.258183; 5/39, 13/302)

## Objective

Cycles 17 and 18 showed that extra SFT steps and prompt-level name injection both
lower loss without moving functional results. Cycle 19 tested a different single
variable: halve the SFT learning rate (1e-4 instead of 2.5e-4) on the proven
corpus v11 and mixture, to see whether a gentler curve preserves syntax and
generalisation while still learning the task distribution. Everything else was
held at the cycle-15/17 shape: 3,000 steps, warmup 150, mixture instruction 0.55 /
continuation 0.15 / task 0.20, init cycle-15 pretrain best step 30,000.

## Training

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle19-29m-sft-v11-04d3e0b65d4d` |
| Init | cycle-15 pretrain best step 30,000 (weights only) |
| Steps | 3,000 |
| LR / warmup | 1e-4 / 150 |
| Mixture | instruction 0.55, continuation 0.15, task 0.20 |
| Tokens seen | 11,780,772 |
| Elapsed | 1,086.08 s |
| Best validation | **1.254196** (instruction val **0.916604**) at step 3,000 |
| Checkpoint SHA-256 (step 3,000) | `973bf365026b4c964d7b8549ad3aaf026b856ab8ec418b8fdadc5bbc7a585dbc` |

| Validation step | Validation loss | Instruction val loss |
| --- | --- | --- |
| 250 | 1.275388 | 0.957114 |
| 500 | 1.280102 | 0.953055 |
| 750 | 1.278719 | 0.947767 |
| 1,000 | 1.274919 | 0.943392 |
| 1,250 | 1.272261 | 0.939179 |
| 1,500 | 1.263841 | 0.932961 |
| 1,750 | 1.268285 | 0.931879 |
| 2,000 | 1.260733 | 0.925125 |
| 2,250 | 1.258169 | 0.922404 |
| 2,500 | 1.256475 | 0.919769 |
| 2,750 | 1.255581 | 0.917572 |
| 3,000 | 1.254196 | 0.916604 |

The half learning rate removed the re-warmup spike seen at 2.5e-4 (cycle 17/18
step 250 ≈ 1.328) and produced the smoothest SFT curve so far, but the final
validation loss is still above cycle 15's 1.250435-at-4,500 equivalence point and
instruction validation remains worse than the cycle-15 SFT best (0.931543 at
step 3,000). Loss is reported for trajectory only; promotion is functional.

## Frozen benchmark (39 tasks, 17 categories)

Decoding: BOS, temperature 0, `max_new_tokens` 140, repetition penalty 1.1.
Functional execution in the WSL2 Ubuntu-24.04 sandbox (user `nobody`, private net
namespace, 512 MB address space, 128 procs, 12 s/task).

| Checkpoint | Functional | Syntax | Non-empty | Immediate EOS | Repetition |
| --- | --- | --- | --- | --- | --- |
| step 1,500 | 3 / 39 (7.69%) | 36 / 39 (92.31%) | 38 / 39 | 1 / 39 | 34 / 39 |
| step 2,500 | 2 / 39 (5.13%) | 36 / 39 (92.31%) | 39 / 39 | 0 / 39 | 35 / 39 |
| step 3,000 | 2 / 39 (5.13%) | 36 / 39 (92.31%) | 39 / 39 | 0 / 39 | 34 / 39 |

Passing tasks:

- step 1,500: `py-list-003`, `py-algo-001`, `py-nl-001`
- step 2,500: `py-list-003`, `py-algo-001`
- step 3,000: `py-list-003`, `py-algo-001`

Contained-name rate stayed **0 / 39** at all three checkpoints (the frozen suite
expects five tasks that never state a name; see the fairness note below).

Failure stages at step 1,500: 32 test, 3 parse, 1 exec. The only immediate-EOS
sample was `py-debug-001` at step 1,500; both later checkpoints are non-empty and
substantive on all 39 tasks.

Representative failure messages (step 1,500):

- `NameError: name 'multiply' is not defined` (`py-basic-002`)
- `NameError: name 'two_sum' is not defined` (`py-algo-002`)
- `NameError: name 'read_lines' is not defined` (`py-file-001`)
- `NameError: name 'Point' is not defined` (`py-types-002`)
- `TypeError: BankAccount.__init__() missing 2 required positional arguments`
- `SyntaxError: '[' was never closed` (`py-list-001`), `unmatched ']'` (`py-std-001`), `unterminated string literal` (`py-async-002`)

Outputs: `docs/evaluation/phase7_python_benchmark_v11_cycle19_pen1p1.json`,
`…_c0_functional.json` (step 1,500), `…_c1_functional.json` (step 2,500),
`…_c2_functional.json` (step 3,000).

## 302-task held-out development split (visible only)

| Subset | Cycle 15 | Cycle 17 | Cycle 18 | Cycle 19 |
| --- | --- | --- | --- | --- |
| Authored | 6 / 48 | 5 / 48 | 4 / 48 | 6 / 48 |
| HumanEval | 6 / 164 | 6 / 164 | 7 / 164 | 5 / 164 |
| MBPP | 1 / 90 | 1 / 90 | 0 / 90 | 0 / 90 |
| **Overall** | **13 / 302 (4.30%)** | **12 / 302 (3.97%)** | **11 / 302 (3.64%)** | **11 / 302 (3.64%)** |
| Name-agnostic | 14 / 302 (4.64%) | 12 / 302 (3.97%) | 13 / 302 (4.30%) | 11 / 302 (3.64%) |
| Syntax | 89.74% | 92.72% | 89.40% | 90.73% |

Evaluated at step 1,500 (the functional peak). Failure stages: 259 test, 28
parse, 4 exec. Non-empty 302/302. MBPP alias candidates 69, passed 0, so the
name-agnostic count is identical to strict (11/302) — unlike cycle 18, the low-LR
model produced no single-function MBPP solution that the alias binding could map
to the tested name.

Output: `docs/evaluation/phase7_python_heldout_v1_cycle19_pen1p1.json`.

## Decision

Cycle 19 is not promoted. The lower learning rate improved curve smoothness and
held syntax at 36/39, but functional results (3/39 benchmark, 11/302 held-out)
are below cycle 15 (5/39, 13/302) and cycle 17 (4/39, 12/302), and tie cycle 18
on held-out (11/302) while losing its name-agnostic edge (11 vs 13/302). The
best checkpoint remains **cycle 15** (`0fa9f6fb…`, 5/39 benchmark, 13/302
held-out strict, 14/302 name-agnostic).

Three cycles of learning-rate, mixture-length and prompt-surface changes have now
left functional results flat while loss and syntax vary. The surviving bottleneck
signal is semantic: most failures reach the test stage with plausible code that
names the wrong function or implements the wrong operation. The next cycle
returns to the cycle-15-exact recipe (LR 2.5e-4, 1,500+3,000 steps) to confirm
the reference point reproduces, while the following data work targets
execution-verified code per problem (rejection-sampled self-distillation on MBPP
train problems, excluding benchmark and held-out tasks by construction).

## Caveats

- The frozen suite's ceiling for a general model is ~33–34/39 because five tasks
  (py-list-002, py-exc-002, py-file-001, py-file-002, py-async-002) never state
  the expected function name and py-test-002 expects `is_even` while its test
  calls `test_is_even`. Functional and name-agnostic numbers are both reported.
- Held-out functional results require the WSL2 sandbox; nothing is reported as
  passed without execution evidence.
