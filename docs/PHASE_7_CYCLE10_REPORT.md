# Phase 7 Cycle 10 Report — extended continuation on corpus v9

Date: 2026-11-11 (training) / 2026-11-12 (evaluation)
Run: `phase7-python-cycle10-behaviour-extension-44a45ab86a0e`
Resumed from: cycle-9 `checkpoint_best_step_00002000.pt` (`f801dc7820c8b86b…`)

## Objective

Cycle 9 raised held-out functional results for the first time (HumanEval 4 → 6
of 164, MBPP 0 → 1 of 90 name-agnostic) but moved the frozen benchmark from 4
to 3 of 39. Cycle 10 tests whether that gain was **step-limited** rather than
mixture-limited:

> If the behaviour-stating corpus is trained for three times longer than cycle
> 9, held-out functional correctness should rise beyond 6/164 and 1/90, and the
> frozen benchmark should exceed 4/39.

The corpus, mixture shares, batch size and tokenizer are unchanged from cycle 9,
so the only manipulated variable is the number of steps.

## Run configuration

| Parameter | Value |
|---|---|
| Parameters | 29,676,544 |
| Target global step | 5,000 (2,000 resumed + 3,000 new) |
| Batch size | 16 |
| Learning rate | 1.5e-4, warmup 150, cosine-to-linear decay reconstructed for 5,000 steps |
| Pool shares | instruction 0.55 / continuation 0.15 / task_pairs 0.20 / code 0.10 |
| Corpus | v9, 136,922 records / 28,183,167 tokens (`88a9f9db…`) |
| Validation | steps 3,000 and 4,000; selection on instruction validation loss |
| Tokens seen (cumulative) | 19,037,459 |
| Train loss (last step) | 1.113338; mean over 150 logged steps 1.116 |
| Validation loss | 1.441476 @3000, 1.418912 @4000 |
| Instruction validation loss | 1.015222 @3000, **0.992394 @4000** |
| Probe (8 tasks) | non-empty 1.0, immediate EOS 0.0, mean 55.38 → 59.12 tokens |
| VRAM | 7,746 MB reserved peak, 738 MB allocated peak |
| Disk | 5,330,153,472 B free at start, 3,254,202,368 B free at evaluation end |
| Duration | ≈840 s (21:35–21:49 local) |

Checkpoint hashes:

- `checkpoint_best_step_00004000.pt` — `5c811e9209a2e6004c03ab34934bb87a64fe35b151d73c35f660023c90cac41c`
- `checkpoint_step_00005000.pt` — `91a474383af2ca2d14a494a08d543c779d640a508b90be90b1665a336dbe9328`

The final step-5,000 checkpoint was written without a validation pass (selection
only runs at the 1,000-step boundaries); it is retained as the latest checkpoint,
not as a promoted one.

## Results — frozen benchmark (39 tasks, greedy, penalty 1.1)

| Metric | Cycle 7 @1000 | Cycle 9 @2000 | Cycle 10 @4000 |
|---|---|---|---|
| Non-empty | 100% | 100% | 100% (39/39) |
| Python syntax valid | **94.87%** (37/39) | 92.31% (36/39) | 92.31% (36/39) |
| Expected solution contained | 0.00% | 2.56% (1/39) | 2.56% (1/39) |
| Substantive (≥2 lines) | — | — | 97.44% (38/39) |
| Immediate EOS | 0.00% | 0.00% | 0.00% |
| Mean completion tokens | 46.49 | 45.51 | 49.54 |
| Mean repeated-line rate | — | 2.46% | 4.86% |
| **Functional pass (sandbox)** | **10.26%** (4/39) | 7.69% (3/39) | 7.69% (3/39) |
| Failure stages | 30 test / 3 exec / 2 parse | 28 / 7 / 3 | 27 / 6 / 3 |

Cycle 10 passes `py-cond-002`, `py-algo-001`, `py-nl-003`. Compared with cycle
9 it gains `py-cond-002` (print 1…10 with a loop; the generated
`for i in range(1, 11): print(i)` satisfies the task) and loses `py-rec-001`
(`sum_list` recurses on `numbers` instead of `numbers[1:]` → `RecursionError`).
The passing set is again unstable: three cycles, three different 3–4 task sets.

Execution-stage failures: `py-cond-003` (`return` outside function),
`py-exc-001` (`NameError: items`), `py-exc-002` (`TypeError` comparing str and
int), `py-file-001` (`FileNotFoundError: file.txt`), `py-async-001`
(duplicate argument `state`), `py-project-001` (`SystemExit: 1`). Parse-stage
failures are truncated outputs: `py-arith-001` (unclosed `[`), `py-file-002`
(unterminated triple quote), `py-test-001` (unclosed `(`).

Failure-type counts for the 27 test-stage failures: 19 `AssertionError`,
3 `NameError`, 3 `TypeError`, 1 `RecursionError`, 1 `AttributeError`.

## Results — visible held-out suite (302 tasks)

The new Level-2 suite (`docs/evaluation/phase7_python_heldout_v1.jsonl`, 322
tasks = 302 visible + 20 hidden) was run with `--visibility visible` on the
cycle-10 best checkpoint. Hidden tasks were not executed and did not influence
selection.

| Split | Tasks | Syntax valid | Strict pass | Name-agnostic pass |
|---|---:|---:|---:|---:|
| MBPP (511–600) | 90 | 79 (87.78%) | 0/90 | **3/90 (3.33%)** |
| HumanEval | 164 | 148 (90.24%) | **5/164 (3.05%)** | 5/164 |
| Authored (v1) | 48 | 44 (91.67%) | **2/48 (4.17%)** | 2/48 |
| **Overall** | **302** | **271 (89.74%)** | **7/302 (2.32%)** | **10/302 (3.31%)** |

Failure stages over 302 tasks: 261 test, 31 parse, 2 exec, 1 timeout
(`HumanEval_83`, 12 s sandbox limit). Non-empty 99.67% (301/302); no zero-token
outputs.

Name-agnostic MBPP passes: `mbpp:562`, `mbpp:587`, `mbpp:600` (3 of 66 alias
candidates). HumanEval passes: `_23`, `_28`, `_31`, `_35`, `_53`. Compared with
cycle 9 under the same canonical protocol (6/164: `_22`, `_23`, `_28`, `_31`,
`_35`, `_60`), cycle 10 loses `_22` and `_60` and gains `_53` — a net −1 task,
which is within one-task noise on 164 prompts.

Authored results by category (visible tasks only): algorithms 1/9
(`auth-v1-f19`), debugging 1/5 (`auth-v1-d04`), engineering 0/8, functions 0/7,
fundamentals 0/10, natural language 0/1, OOP 0/4, software development 0/4.
Two of 20 visible tasks that the model had never seen were solved from their
behaviour statements; the suite is new, so this is a baseline, not a trend.

## Failure analysis

1. **Name binding still fails, now at variable level as well as function level.**
   `py-list-002` generates `word_counts` where the frozen test asserts `counts`;
   `py-cond-001` generates `fizzBuzz` where the test calls `fizzbuzz`.
2. **Missing imports.** `py-nl-002` emits `re.findall(...)` with no `import re`.
   The model reproduces idioms but not their dependencies.
3. **Off-by-one recursion.** `sum_list` recurses on the same list instead of the
   tail slice — a plausible-looking, syntactically valid, non-terminating
   implementation.
4. **Truncation at the 140-token generation budget** produces three of the three
   parse failures on the benchmark and 31 of 302 on the held-out suite.
5. **Benchmark fairness note.** `py-list-002` asserts a variable named `counts`
   that the prompt never mentions. The task is not solvable from the instruction
   alone. The frozen suite is left unchanged; it is one of 39 tasks, so strict
   scoring understates instruction-solvable performance by at most 2.6 points.

## Interpretation

1. The cycle-9 functional gain was **not** step-limited. Tripling the steps on
   the same corpus left the frozen benchmark at 3/39, moved HumanEval from 6 to
   5 of 164 and MBPP from 1 to 3 of 90 (name-agnostic). Two of three functional
   measures are flat or down; the MBPP change is +2 tasks on an easier split.
2. Instruction validation loss reached its best value in the project's history
   (0.992394 vs 1.011471), yet functional performance did not improve. Selection
   on instruction loss continues to be a weak proxy for execution correctness —
   this is now the clearest measured divergence in the project.
3. Syntax is stable at 92.31% on the benchmark but no longer improving. More
   steps at a decaying learning rate do not fix the semantic failures listed
   above; they are data/objective problems, not optimisation problems.
4. The new 302-task suite gives the project its first independent functional
   baseline beyond MBPP/HumanEval: 7/302 strict, 10/302 name-agnostic.
5. The model is not Python-mastered. Best measured results remain 4/39 frozen
   (10.26%), 6/164 HumanEval (3.66%), 3/90 MBPP name-agnostic (3.33%).

## Decision

- The promotion gate (functional above 4/39 **without** syntax below 94.87%) is
  **not met**: 3/39 functional, 92.31% syntax. No promotion to best-functional.
- Best checkpoints by role:
  - best functional (frozen benchmark): cycle-7 IFT v8 `checkpoint_best_step_00001000.pt`
    (`2690e5ab9b017cdd…`), 4/39.
  - best instruction-fit: cycle-10 `checkpoint_best_step_00004000.pt`, instruction
    validation loss 0.992394.
  - best HumanEval: cycle-9 `checkpoint_best_step_00002000.pt`, 6/164.
- No further continuation on corpus v9 is justified: two cycles with the same
  mixture moved held-out results by one task. Cycle 11 changes the data, not the
  step count:
  1. variable-name adherence pairs (state the container name in the instruction
     and use it in the response);
  2. import-completeness pairs (functions that require `re`, `math`, `collections`);
  3. truncation-aware training targets (teach a shorter, complete implementation
     instead of letting the model run into the 140-token cut);
  4. replay the 2 failing authored categories (fundamentals 0/10, functions 0/7)
     as new, non-benchmark examples.

## Artifacts

- Run: `studio/workspace/runs/phase7-python-cycle10-behaviour-extension-44a45ab86a0e`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v10_cycle10_pen1p1.json`
- Functional sandbox: `docs/evaluation/phase7_python_benchmark_v10_cycle10_pen1p1_functional.json`
- Held-out suite run (302 visible): `docs/evaluation/phase7_python_heldout_v1_cycle10_c10_visible.json`
- Held-out suite definition: `docs/evaluation/phase7_python_heldout_v1.jsonl`
  (+ `_manifest.json`)
- Training log: `studio/workspace/cycle10_train.log`
