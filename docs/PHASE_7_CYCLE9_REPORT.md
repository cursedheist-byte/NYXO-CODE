# Phase 7 Cycle 9 Report — behaviour-stating verified task pairs

Date: 2026-11-11
Run: `phase7-python-cycle9-behaviour-pairs-f14eb38af426`
Resumed from: cycle-7 `checkpoint_step_00001000.pt` (SHA-256 prefix `2690e5ab9b017cdd`)

## Objective

Cycles 5–8 showed that mixture changes move syntax and formatting but not
functional correctness. Cycle 9 tested one specific hypothesis:

> If verified training pairs state the required function name, signature and
> input→output examples in the instruction, the model will bind arguments
> correctly and produce behaviourally correct short functions.

Corpus v9 adds 818 execution-verified MBPP behaviour pairs (name + signature +
up to three public `test_list` assertions) to the `task_pairs` pool and raises the
pool share from 0.10 to 0.20.

## Corpus v9

| Property | Value |
|---|---|
| Parent | corpus v8, carried forward byte-for-byte |
| Train records | 136,922 (v8: 136,104) |
| Train tokens | 28,183,167 |
| Train bytes / sha256 | 289,703,435 / `88a9f9dbca9e48102aaf5c7fe5f9977a65478b6fa00452031ee141eaa009ef3d` |
| Validation | 3,689 records / 819,304 tokens, sha256 `f00ffbaa452a290f…` (unchanged) |
| New behaviour pairs | 818 |
| Pools | instruction 48,918 · continuation 16,897 · code 68,623 · task_pairs 2,484 |
| Benchmark contamination | 0 |
| Skipped | 102 not verified, 47 not single function, 7 no usable examples |

Each new record is `generated_from_sourced`: the response is the original
execution-verified MBPP code, unchanged; the instruction is generated from the
sourced prompt text and the public assertions. Provenance records MBPP commit
`0eebfd403ba438bfd14cb70b9b24a7745c997083`, CC-BY-4.0, the row id, the
verification note and the parent record `pyv5-mbpp:{task_id}`. MBPP 511–600
(the dev split) and HumanEval remain excluded.

## Run configuration

| Parameter | Value |
|---|---|
| Parameters | 29,676,544 |
| Target global step | 2,000 (1,000 resumed + 1,000 new) |
| Batch size | 16 |
| Learning rate | 1.5e-4, warmup 150, linear decay reconstructed for 2,000 steps |
| Pool shares | instruction 0.55 / continuation 0.15 / task_pairs 0.20 / code 0.10 |
| Validation | step 2,000 only; selection on instruction validation loss |
| Checkpoints | `checkpoint_best_step_00002000.pt`, `checkpoint_final.pt` |
| Tokens seen (cumulative) | 7,465,553 |
| Train loss (last step) | 0.910319 |
| Validation loss / instruction validation loss | 1.433377 / 1.011471 |
| Probe | non-empty 1.0, immediate EOS 0.0, mean 64.0 tokens |
| VRAM | 6,144 MB reserved, 6,124,229,632 B peak |
| Disk | 6,394,429,440 → 5,660,610,560 B free |
| Duration | 255.87 s |

Checkpoint hashes:

- `checkpoint_best_step_00002000.pt` — `f801dc7820c8b86b20c5f65c2d746a1ac5d3b19b8884f278018d4271d658acd9`
- `checkpoint_final.pt` — `ffbf77a8b1496fb9579e74654d1c0e071c4298b08dcabb0d22e0338ad575e068`

## Results — frozen benchmark (39 tasks, greedy, penalty 1.1)

| Metric | Cycle 7 @1000 | Cycle 8 @2500 | Cycle 9 @2000 |
|---|---|---|---|
| Non-empty | 100% | 100% | 100% |
| Python syntax valid | **94.87%** (37/39) | 84.62% (33/39) | 92.31% (36/39) |
| Expected solution contained | 0.00% | 0.00% | 2.56% (1/39) |
| Immediate EOS | 0.00% | 0.00% | 0.00% |
| Mean completion tokens | 46.49 | 48.08 | 45.51 |
| **Functional pass (sandbox)** | **10.26%** (4/39) | 5.13% (2/39) | **7.69%** (3/39) |
| Failure stages | 30 test / 3 exec / 2 parse | 31 / 1 / 5 | 28 / 7 / 3 |

Cycle 9 passes `py-rec-001`, `py-algo-001`, `py-nl-003`. It loses
`py-basic-002`, `py-debug-002` and `py-nl-001`, which passed in cycle 7; the
passing set is not stable across runs. `py-nl-003` (return whether a number is
even) now returns `number % 2 == 0` and passes; `py-basic-003` still returns a
nonsense list and `py-cond-003` still returns the number instead of a parity
result.

Name errors rose from 8 (cycle 7) to 10:
`py-basic-002`, `py-list-002`, `py-cond-001`, `py-algo-002`, `py-exc-001`,
`py-exc-002`, `py-file-002`, `py-async-001`, `py-async-002`, `py-test-001`.
Even though corpus v9 states the exact name in every new pair, name adherence did
not improve.

All three completion-mode benchmark tasks generate syntactically valid code
(3/3), as in cycles 7–8.

## Results — HumanEval held-out (164 prompts, canonical completion)

| Metric | Cycle 7 @1000 | Cycle 8 @2500 | Cycle 9 @2000 |
|---|---|---|---|
| Zero-token outputs | 0/164 | 0/164 | 0/164 |
| Non-empty | 100% | 100% | 100% |
| Syntax valid | 82.93% | 88.41% | 85.37% (140/164) |
| **Functional pass** | 4/164 (2.44%) | 4/164 (2.44%) | **6/164 (3.66%)** |
| Failure stages | 130 test / 28 parse / 2 timeout | 141 / 19 / 0 | 133 / 24 / 1 |

Passing tasks: `HumanEval_22`, `_23`, `_28`, `_31`, `_35`, `_60`. Cycle 9 keeps
22/23/31/35, regains 28 and adds 60 (`return n * (n + 1) // 2`). This is the
first measured functional gain on the held-out HumanEval split (+2 tasks, +50%
relative) since the canonical protocol was fixed.

## Results — MBPP held-out (90 tasks, instruction mode)

The dev harness had a defect: the prompt-final newline strip introduced for
canonical completion prompts was also applied to instruction-template MBPP
prompts. Inside the trained `### Response:\n` boundary that strip changes the
context and degrades generation (probe on MBPP/511: stripped prompt →
`"\n    T = 1\ndef factors_sum(n): …"`, kept prompt → `"def factors_sum(n): …"`).
`scripts/evaluate_python_dev.py` now strips only for HumanEval canonical.
Both measurements are retained.

| Checkpoint | Prompt handling | Syntax | Strict pass | Name-agnostic pass |
|---|---|---:|---:|---:|
| Cycle 9 @2000 | stripped (defective) | 55/90 (61.11%) | 0/90 | 0/90 |
| Cycle 9 @2000 | kept (correct) | **86/90 (95.56%)** | 0/90 | **1/90 (1.11%)** |
| Cycle 7 @1000 | kept (correct) | 82/90 (91.11%) | 1/90 | 1/90 |

Cycle 9 produces the first MBPP held-out name-agnostic functional pass and the
highest MBPP syntax measured for this model family. One task is not evidence of
solving MBPP, but it is a change from the previous 0/70–0/90 results.

## Interpretation

1. The behaviour-stating pair hypothesis produced a real but small gain on the
   two held-out functional splits: HumanEval 4 → 6 of 164 and MBPP 0 → 1 of 90
   (name-agnostic), with MBPP syntax at 95.56%. The frozen benchmark moved from
   4 to 3 of 39, which is one task and within the noise of a 39-task suite.
2. Names still do not transfer. The new pairs contain the exact function name
   and signature, yet benchmark NameErrors rose from 8 to 10. Copying an
   identifier from the instruction is still not reliable.
3. One thousand steps is a short continuation with a single validation point.
   The cycle-9 checkpoint was selected on instruction validation loss, which
   remains a poor proxy for functional ability (the best instruction loss of
   cycle 8 was also the worst functional checkpoint).
4. The model is not Python-mastered. Best measured functional results remain
   4/39 frozen (10.26%), 6/164 HumanEval (3.66%), 1/90 MBPP (1.11%).

## Decision

- The promotion gate (functional pass above 4/39 **without** instruction syntax
  below 94.87%) is **not met**: 3/39 functional, 92.31% syntax. No promotion.
- Best overall checkpoint remains cycle 7 IFT v8 `checkpoint_best_step_00001000.pt`
  (`2690e5ab9b017cdd`). Cycle 9 checkpoints are retained as experiment evidence.
- Cycle 10 hypothesis: the behaviour-pair gain is step-limited, not mixture-
  limited. Resume `checkpoint_best_step_00002000.pt` on corpus v9 for 3,000
  further steps (global 5,000) with validation every 1,000 steps, and compare
  held-out HumanEval and MBPP against cycle 9. Gate: functional above 4/39 on
  the frozen benchmark without syntax below 94.87%.
- Disk headroom is 5.3 GB at the end of cycle 9. At 356 MB per checkpoint a
  3,000-step run with three validations costs at most ~1.4 GB; the run will be
  stopped if free space approaches 3 GB.

## Artifacts

- Corpus v9: `studio/workspace/datasets/nyxo-code-python-corpus-v9`
- Run: `studio/workspace/runs/phase7-python-cycle9-behaviour-pairs-f14eb38af426`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v10_cycle9_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v10_cycle9_pen1p1_functional.json`
- HumanEval canonical: `docs/evaluation/phase7_python_dev_v10_cycle9_he_canonical_rstrip.json`
- MBPP corrected / defective: `docs/evaluation/phase7_python_dev_v10_cycle9_mbpp_keepnl.json`,
  `docs/evaluation/phase7_python_dev_v10_cycle9_mbpp.json`
- Cycle-7 MBPP re-score: `docs/evaluation/phase7_python_dev_v8_c7best_mbpp_keepnl.json`
- Training log: `studio/workspace/cycle9_train.log`
