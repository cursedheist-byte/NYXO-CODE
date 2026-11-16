# Phase 7 — Python Specialization, Cycle 12

Exact-name, renamed-name and strict-import pairs, built on corpus v10 and
trained from the cycle-11 best checkpoint. Evaluated against the frozen 39-task
benchmark and the 302-task held-out suite. No promotion; the cycle-13 capacity
experiment is running.

## Objective

Cycle 11 left every held-out split above cycle 10 but the frozen benchmark at
2/39. Its failure list pointed at identifier adherence: the response defined
`fizzBuzz` when the tests called `fizzbuzz`, defined a helper instead of the
tested function, or defined nothing for prompts that never name a function.
Cycle 12 attacked that directly, and made checkpoint selection honour the
configured learning rate for the first time since the scheduler-base defect was
found.

## Corpus v11

Carries the v10 train/validation/dev files forward byte-for-byte and appends
631 sandbox-verified pairs.

| Artifact | Records | Tokens | Bytes | SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `train.jsonl` | 138,062 | 28,413,102 | 291,846,573 | `d65b4b245e6b322fb523e91c7a98f087b32a60fd9dca7793c15669267546338f` |
| `validation.jsonl` | 3,689 | 819,304 | — | `f00ffbaa452a290f4dd770bbd02e5b27fa053326e50aca587586e7f2cd5e7bcb` |

Dataset id `fafc3c9a670d962f605c6bb9ad5b4674`; parent v10 instance
`3b53846214998cd03acbdeed2a546237`.

New pairs by kind:

| Kind | Added | Verification |
| --- | ---: | --- |
| `name_adherence` | 170 | 177 candidates from verified MBPP training solutions with non-snake-case names; both code and tests renamed to snake_case, re-executed in the WSL2 sandbox |
| `exact_name` | 250 | verified solutions with snake_case names, re-rendered with an explicit "must be named exactly" instruction; response code unchanged |
| `strict_import` | 141 | verified solutions with a standard-library import, executed with an empty prelude so the import can only come from the response |
| `authored` | 70 | 30 fundamentals, 24 functions, 6 unnamed-prompt, 10 import tasks; all 70 passed sandbox verification, none rejected |

Contamination: 2 pairs dropped (normalized 4-gram Jaccard ≥ 0.6 against the
frozen benchmark or the 322-task held-out suite). The highest similarity of any
accepted new pair to a benchmark or held-out task is 0.5824
(`pyv11-name:831` vs `pyv5-dev-mbpp:564`). MBPP dev ids 511–600, HumanEval, the
frozen benchmark and the held-out suite are not trained on.

## Run

| Field | Value |
| --- | --- |
| Run id | `phase7-python-cycle12-exact-names-c4a2e26978c7` |
| Resume | cycle-11 `checkpoint_best_step_00005000.pt` (`17683229037af6b3…`) |
| Steps | 5,000 → 6,000 (1,000 steps) |
| Batch | 16 |
| Learning rate | 3.5e-4 base, warmup 150; first resumed step measured 4.79e-5 (the configured base is now applied) |
| Tokens | 23,016,573 cumulative (3.95 M added) |
| Elapsed | 289.07 s |
| Validation loss | 1.405863 (step 6,000) |
| Instruction validation loss | 0.977716 (best across all cycles; cycle 11: 0.981555) |
| Probes | non-empty 1.0, immediate EOS 0.0, mean 55.88 tokens |
| VRAM | 6,420 MB reserved, 737 MB allocated |

The resumed run measured `lr = 4.786e-5` at step 5,200 — exactly
3.5e-4 × (6,000 − 5,200) / (6,000 − 150) — confirming the `initial_lr` fix.

Checkpoints:

| File | Step | SHA-256 |
| --- | ---: | --- |
| `checkpoint_step_00005500.pt` | 5,500 | `326ad72f5c97bff5e67f23ab3201779c691a85fbc5b133a0c4302dbd21ad6651` |
| `checkpoint_step_00006000.pt` | 6,000 | `6739cf99fd8803e253000896dcf8e6dc27a8418c8abb969f715b59f4e73ba2a7` |
| `checkpoint_best_step_00006000.pt` | 6,000 | `c5ba7eb325b0bd04883cb4cf1ceb40b6181e1684d5f9901222be8b25a02820d5` |
| `checkpoint_final.pt` | 6,000 | `f20be9f63c4fad2db7554a4c6429f889b7c8cc695b6ee24b87ece6f2aab3c57f` |

## Frozen benchmark (39 tasks)

All three checkpoints decoded with the frozen prompts, greedy decoding,
repetition penalty 1.1, 140-token budget; every completion executed in the
WSL2 sandbox.

| Checkpoint | Non-empty | Syntax | Functional | Mean tokens | Stages |
| --- | ---: | ---: | ---: | ---: | --- |
| Cycle 11 @5000 | 100% | 94.87% | 2/39 = 5.13% | 44.0 | test 32, exec 3, parse 2 |
| Cycle 12 @5500 | 100% | 97.44% | 3/39 = 7.69% | 38.33 | test 32, exec 3, parse 1 |
| Cycle 12 @6000 | 100% | 94.87% | 1/39 = 2.56% | 41.67 | test 33, exec 2, parse 2, timeout 1 |

Passing sets differ entirely: cycle 11 passes `py-basic-002`, `py-algo-001`;
cycle 12 @5500 passes `py-rec-002`, `py-async-001`, `py-nl-001`; cycle 12 @6000
passes none of those and only `py-async-001`. This is checkpoint-to-checkpoint
churn around 2–4 tasks, not a capability gain. The all-time best remains
cycle 7 at 4/39.

## Held-out suite (302 visible tasks)

Greedy decoding, repetition penalty 1.1, canonical HumanEval prompts.

| Checkpoint | Strict | Name-agnostic | Syntax | MBPP 90 | HumanEval 164 | Authored 48 | MBPP syntax | HumanEval syntax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cycle 11 @5000 | 11/302 = 3.64% | 13/302 = 4.30% | 93.05% | 0/90 | 7/164 | 4/48 | 95.56% | 92.07% |
| Cycle 12 @5500 | 7/302 = 2.32% | 7/302 = 2.32% | 91.39% | 0/90 | 3/164 | 4/48 | 95.56% | 87.20% |
| Cycle 12 @6000 | 8/302 = 2.65% | 8/302 = 2.65% | 90.73% | 0/90 | 5/164 | 3/48 | 95.56% | 90.24% |

Cycle 12 regressed on the held-out suite: fewer HumanEval passes, lower
HumanEval syntax (92.07% → 87.20% at 5500), 26 parse failures instead of 21.
The authored rows improved syntax (91.67% → 97.92% at 5500) but not functional
passes. MBPP stayed at 0/90 and its alias pass fell from 2 to 0.

## Failure analysis

1. **The renamed pairs taught lowercasing, not adherence.** MBPP dev task 511
   now returns a correct-looking `min_sum` where the tested name is
   `find_Min_Sum`. The model applies a snake_case prior to names it recalls from
   pretraining, which is exactly the reverse of what several MBPP tasks need.
2. **The benchmark's name errors persist where the prompt does state the name**
   (`fizzbuzz`, `two_sum`), so the remaining failures are not only a renaming
   problem: those completions still do not define the requested function.
3. **Truncation and non-termination remain.** Parse failures rose to 26 on the
   suite (unterminated strings, unclosed calls) and the benchmark produced one
   timeout (`py-exc-001`) at step 6,000.
4. **Selection on instruction loss is misleading.** Instruction validation loss
   was best ever at step 6,000 (0.977716) while functional results were worst
   among the three checkpoints (1/39 benchmark). Selection must use held-out
   functional results.
5. **Benchmark specification defect (blocking the 100% gate).** Five frozen
   tasks never state the identifier their tests require:
   `py-list-002` (module variable `counts`), `py-exc-002` (`parse_int`),
   `py-file-001` (`read_lines`), `py-file-002` (`write_lines`) and
   `py-async-002` (`main`). `py-test-002` asks for `is_even` but the test expects
   a pytest function named `test_is_even`. No model can infer these names from
   the prompts without memorising the benchmark, which the mission forbids. The
   frozen 39-task suite therefore cannot reach 39/39 by construction; the
   achievable ceiling for a general model is 33–34/39 unless the suite is
   revised or scored name-agnostically at owner direction.

## Decision

- **No promotion.** Cycle 12 does not beat cycle 7's 4/39 and regresses the
  held-out suite; the best checkpoint remains cycle 7
  `checkpoint_best_step_00002690.pt` (`2690e5ab9b017cdd…`).
- **Data-side lever is exhausted at 29.7M parameters.** Twelve cycles of
  corpus work (v4–v11) peak at 4/39; the 29.7M model's syntax is 94.9–97.4%
  while functional behaviour stays at 2–8%. Two independent data additions
  (cycle 11 import/variable pairs, cycle 12 name pairs) moved held-out slices
  but not the benchmark.
- **Cycle 13: capacity.** A fresh 64,654,080-parameter model
  (`configs/model/phase7_python_64m_ctx512.json`, 12 layers, hidden 640, 10
  heads, FFN 2,560, tied embeddings, no external weights) is pretraining on
  corpus v11 at 6e-4, then will be SFT'd with the v11 mixture. First attempt at
  batch 16 hit CUDA OOM at step 2 (8.15 GiB allocated of 8.36 GiB allowed);
  relaunched at batch 8 with 16,000 steps to hold the token budget constant.
- **Benchmark fairness needs an owner decision.** Recommended: keep the frozen
  suite for continuity, add a name-agnostic variant of the five under-specified
  tasks as a supplementary metric, and report both. Do not modify the frozen
  suite unilaterally.

## Artifacts

- Corpus: `studio/workspace/datasets/nyxo-code-python-corpus-v11/`
- Builder: `scripts/build_python_corpus_v11.py`, `scripts/training_tasks_v11.py`
- Run: `studio/workspace/runs/phase7-python-cycle12-exact-names-c4a2e26978c7/`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v11_cycle12_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v11_cycle12_pen1p1_functional.json`
- Benchmark @5500: `docs/evaluation/phase7_python_benchmark_v11_cycle12_step5500_pen1p1{,_functional}.json`
- Suite: `docs/evaluation/phase7_python_heldout_v1_cycle12_c12_step{5500,6000}_visible.json`
- Logs: `studio/workspace/cycle12_train.log`, `studio/workspace/cycle12_suite{5500,6000}.log`
