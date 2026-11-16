# Phase 7 — Python Capability Report (v4 pretrain + instruction fine-tune v4–c13)

Date: 2026-11-14
Benchmark: `docs/evaluation/phase7_python_benchmark.json` (39 tasks, 17 categories, frozen)
Functional evaluator: WSL2 isolated sandbox (`scripts/evaluate_python_functional.py`)
Development split: MBPP 511–600 (90) + HumanEval (164), never trained
Held-out suite: `docs/evaluation/phase7_python_heldout_v1.jsonl` (322 tasks: 302 visible + 20 hidden)

## Systems compared

| System | Run | Checkpoint | SHA-256 (16) | Training tokens |
|---|---|---|---|---|
| Python pretrain v4 | `phase7-python-pretrain-v4-29m-resume-3376af2347e0` | `checkpoint_best_step_00012000.pt` | `680888fa81e36986` | 31,896,579 |
| IFT v4 (70% instr / 30% code) | `phase7-python-ift-v4-29m-resume-0bcac8b10436` | `checkpoint_best_step_00003000.pt` | `160daba18a246053` | 12,629,979 |
| IFT v5 (99% instr / 1% code) | `phase7-python-ift-v5-29m-ext-8c85aefd8e5d` | `checkpoint_best_step_00005000.pt` | `5a473141e719a27f` | 22,653,721 |
| IFT v6 (85% instr / 15% code) | `phase7-python-ift-v6-29m-ext-e53c6a1a669c` | `checkpoint_best_step_00007000.pt` | `e64ddcf4062f9deb` | 31,903,251 |
| IFT v7 (60% instr / 20% task pairs / 20% code; corpus v5) | `phase7-python-ift-v7-verified-tasks-6db541e923ed` | `checkpoint_best_step_00010000.pt` | `b293b94a05ae2f3e` | 43,379,022 |
| IFT v8 (50% instr / 20% continuation / 20% task / 10% code; corpus v7) | `phase7-python-ift-v8-continuation-names-7b8180d3864e` | `checkpoint_best_step_00001000.pt` | `2690e5ab9b017cdd` | 43,379,022 + 3,602,348 |
| IFT v9 (35% instr / 45% continuation / 10% task / 10% code; corpus v8) | `phase7-python-ift-v9-continuation-docstring-bb05937b01ae` | `checkpoint_best_step_00002500.pt` | `79d2ff3e6b52839e` | 10,476,732 |
| IFT c9 (55% instr / 15% continuation / 20% task / 10% code; corpus v9, 818 behaviour pairs) | `phase7-python-cycle9-behaviour-pairs-f14eb38af426` | `checkpoint_best_step_00002000.pt` | `f801dc7820c8b86b` | 7,465,553 cumulative |
| IFT c10 (same mixture, 3,000 further steps on corpus v9) | `phase7-python-cycle10-behaviour-extension-44a45ab86a0e` | `checkpoint_best_step_00004000.pt` | `5c811e9209a2e600` | 19,037,459 cumulative |
| IFT c11 (same mixture, corpus v10: 141 import + 300 variable + 68 authored pairs) | `phase7-python-cycle11-adherence-data-f7d86aa4a3bd` | `checkpoint_best_step_00005000.pt` | `17683229037af6b3` | 19,071,773 cumulative |
| IFT c12 (same mixture, corpus v11: 170 renamed-name + 250 exact-name + 141 strict-import + 70 authored pairs) | `phase7-python-cycle12-exact-names-c4a2e26978c7` | `checkpoint_step_00005500.pt` (best functional) / `checkpoint_best_step_00006000.pt` | `326ad72f5c97bff5` / `c5ba7eb325b0bd04` | 23,016,573 cumulative |
| 64.7M capacity: pretrain + SFT (fresh 12L/10H/hidden 640 model, corpus v11) | `phase7-python-cycle13-64m-sft-v11-084cfaf604c7` | `checkpoint_best_step_00002000.pt` (four checkpoints evaluated) | `41cb08ca7413663a` | 88,869,647 pretrain + 3,908,651 SFT |

All systems except the cycle-13 row are 29,676,544-parameter models trained from
scratch on this program's Python corpora. The cycle-13 row is a separate
64,654,080-parameter model, also trained from scratch with no external weights.
Fine-tuning always resumes this program's own checkpoints with optimizer state
and scheduler catch-up; the selection metric is instruction validation loss.

## Method

- Decoding: greedy (temperature 0), BOS, EOS stop, max 120 new tokens,
  repetition penalty 1.0 and 1.1. Penalty 1.1 is reported as the primary
  configuration because 1.0 produces docstring/template loops in this model.
- Syntax: `ast.parse` only. Instruction tasks parse the completion; completion
  tasks parse `prompt + completion`.
- Completion prompts are passed with trailing newline characters stripped before
  encoding. Every training record ends with a standalone `\n` token before EOS,
  so a verbatim prompt ending in `\n` is read as end-of-record (P(EOS) ≈ 0.98).
  When prompt and response are tokenized together the BPE tokenizer merges that
  newline with the first indentation character, so the standalone token never
  appears at a continuation boundary. Stripping it is a template fix, not a task
  change; before/after results are reported separately. Instruction-template
  prompts keep their final newline: that token is part of the trained
  `### Response:\n` boundary, and stripping it degrades generation (see the
  cycle-9 note on MBPP below).
- Expected-solution adherence: whitespace-normalised containment, first-line
  match, exact match against the benchmark's authored reference solution.
- Functional pass rate: generated code is executed **only** inside a WSL2 VM:
  private network namespace, `/mnt` masked with tmpfs, `nobody` user, 512 MB
  address-space limit, 128-process limit, 12 s per-task timeout, minimal
  environment. Nothing is executed on the Windows host.
- Tests were authored from the benchmark prompts and expected behaviour before
  evaluation and never derived from model output
  (`scripts/python_sandbox_tests.py`); provenance is recorded in each functional
  report.
- Benchmark tasks are held out from all training data. The benchmark was authored
  for this program and is not present in `train.jsonl`.
- The functional development split (254 tasks) is scored as MBPP strict, MBPP
  name-agnostic (bind a single generated function to the name the tests call,
  because MBPP prompts omit the name), and HumanEval canonical raw completion.
  Canonical HumanEval is reported both with the prompt verbatim and with
  trailing newlines stripped; the stripped variant is the primary number because
  it matches the training tokenization. Instruction-template prompts (MBPP) are
  passed with their final newline intact. `scripts/evaluate_python_dev.py`;
  never trained.
- The held-out suite adds 68 authored tasks (12 fundamentals, 8 functions, 14
  algorithms, 9 OOP, 13 engineering, 6 debugging, 4 software development, 2
  natural language; 28 easy / 36 medium / 4 hard) to the 254 dev tasks. Each
  authored reference solution was executed against its tests in the same WSL2
  sandbox before use; `exact_match_records` against 136,922 corpus-v9 training
  records is 0 and the maximum 4-gram Jaccard is 0.3718
  (`phase7_python_heldout_v1_manifest.json`). Twenty tasks are marked hidden and
  are reserved for the final mastery evaluation; `--visibility visible` excludes
  them from iteration runs and they never guide checkpoint selection.

## Aggregate results (39 tasks)

| Metric | Pretrain, pen 1.0 | Pretrain, pen 1.1 | v4 @3000, pen 1.0 | v4 @3000, pen 1.1 | v5 @5000, pen 1.1 | v6 @7000, pen 1.1 | v7 @10000, pen 1.1 | v8 @1000, pen 1.1 | v9 @2500, pen 1.1 | c9 @2000, pen 1.1 | c10 @4000, pen 1.1 | c11 @5000, pen 1.1 | c12 @5500, pen 1.1 | c12 @6000, pen 1.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Non-empty | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Substantive (>1 line) | 97.44% | 94.87% | 97.44% | 97.44% | 94.87% | 97.44% | 94.87% | 100% | 100% | 100% | 97.44% | 97.44% | 97.44% | 97.44% |
| Python syntax valid | 71.79% | 84.62% | 66.67% | 87.18% | 84.62% | 92.31% | 87.18% | **94.87%** | 84.62% | 92.31% | 92.31% | 94.87% | **97.44%** | 94.87% |
| Expected solution contained | 0.00% | 0.00% | 2.56% | 2.56% | 2.56% | 2.56% | 0.00% | 0.00% | 0.00% | 2.56% | 2.56% | 0.00% | 0.00% | 0.00% |
| Exact match | 0.00% | 0.00% | 2.56% | 2.56% | 2.56% | 2.56% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Immediate EOS | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| Repetition-free tasks | 41.03% | 53.85% | — | 61.54% | 69.23% | 61.54% | 82.05% | 64.10% | 79.49% | not re-measured | 74.36% (29/39) | 89.74% (35/39) | **92.31%** (36/39) | 84.62% (33/39) |
| Mean repeated-line rate | 22.30% | 12.09% | — | 7.45% | 8.18% | 8.72% | 3.21% | 6.77% | 3.42% | not re-measured | 4.86% | 2.82% | **2.23%** | 3.99% |
| Mean completion tokens | 68.97 | 63.85 | 71.69 | 55.82 | 55.44 | 52.64 | 49.74 | 46.49 | 48.08 | 45.51 | 49.54 | 44.0 | 38.33 | 41.67 |
| **Functional pass (sandbox)** | **2.56%** (1/39) | — | — | **7.69%** (3/39) | **10.26%** (4/39) | **7.69%** (3/39) | **10.26%** (4/39) | **10.26%** (4/39) | **5.13%** (2/39) | **7.69%** (3/39) | **7.69%** (3/39) | **5.13%** (2/39) | **7.69%** (3/39) | **2.56%** (1/39) |

Functional runs use repetition penalty 1.1. Failure stages:

| System | test | exec | parse |
|---|---|---|---|
| Pretrain | 28 | 4 | 6 |
| IFT v4 | 29 | 3 | 4 |
| IFT v5 | 26 | 3 | 6 |
| IFT v6 | 32 | 1 | 3 |
| IFT v7 | 27 | 3 | 5 |
| IFT v8 | 30 | 3 | 2 |
| IFT v9 | 31 | 1 | 5 |
| IFT c9 | 28 | 7 | 3 |
| IFT c10 | 27 | 6 | 3 |
| IFT c11 | 32 | 3 | 2 |
| IFT c12 @5500 | 32 | 3 | 1 |
| IFT c12 @6000 | 33 | 2 | 2 |

Cycle 6 (IFT v7) added 871 execution-verified MBPP pairs at a 20% share but did
not move functional performance: 4/39, same as IFT v5. It did reduce repetition
(repetition-free 82.05%, repeated-line rate 3.21%, the best measured).
Passing task sets are not stable across runs: v4 passed `py-basic-002`,
`py-debug-002`, `py-nl-001`; v5 passed `py-basic-002`, `py-list-003`,
`py-algo-001`, `py-debug-002`; v6 passed `py-basic-002`, `py-algo-001`,
`py-debug-002`; v7 passed `py-arith-001`, `py-list-003`, `py-algo-001`,
`py-debug-002`; v8 passed `py-basic-002`, `py-rec-001`, `py-debug-002`,
`py-nl-001`; v9 passed `py-cond-002`, `py-algo-001`; c9 passed `py-rec-001`,
`py-algo-001`, `py-nl-003`; c10 passed `py-cond-002`, `py-algo-001`,
`py-nl-003`; c11 passed `py-basic-002`, `py-algo-001`. Cycle 12 @5500 passed
`py-rec-002`, `py-async-001`, `py-nl-001` (3/39) and @6000 passed only
`py-async-001` (1/39); the c12 @6000 run also produced one timeout
(`py-exc-001`), which the three-stage table does not show.

Cycle 7 (IFT v8) added 7,625 continuations and 3,442 name-adherence records. It
raised benchmark syntax to a new high (94.87%) and kept functional pass at 4/39;
name errors did not fall (8 vs 7). Cycle 8 (IFT v9) raised continuation share to
0.45 on corpus v8 (16,897 continuations) and completed 3,000 of 3,500 steps: it
lifted canonical HumanEval syntax to 88.41% but cost 10.3 points of benchmark
syntax and halved functional passes, so the mixture is not a net win. Cycle 9
(corpus v9, 818 behaviour-stating MBPP pairs at a 0.20 share, 1,000 steps)
recovered syntax to 92.31% and 3/39 functional; on the held-out splits it
produced the first functional gains since the canonical protocol was fixed
(HumanEval 4 → 6 of 164, MBPP 0 → 1 of 90 name-agnostic), while benchmark
NameErrors rose from 8 to 10. Cycle 10 (same mixture, 3,000 further steps to
global 5,000) reached the lowest instruction validation loss measured so far
(0.992394) but left the frozen benchmark at 3/39 and moved held-out results by
one or two tasks (HumanEval 6 → 5 of 164, MBPP 1 → 3 of 90 name-agnostic), so
the cycle-9 gain is not step-limited. Cycle 11 (corpus v10: 141 import-adherence,
300 variable-adherence and 68 authored compact pairs, 1,000 steps at global
5,000) is the first cycle in which every independent held-out split improved at
once — HumanEval 5 → 7 of 164, authored 2 → 4 of 48, MBPP syntax 87.78% →
95.56%, visible suite 7 → 11 of 302 strict — while the frozen benchmark fell from
3 to 2 of 39 (one task, inside noise for 39 tasks). It also set the best measured
repetition metrics (89.74% repetition-free, 2.82% mean repeated-line rate) and
the lowest instruction validation loss (0.981555), again without a frozen-
benchmark functional gain.

Cycle 12 (corpus v11: 170 renamed-name, 250 exact-name and 141 strict-import
pairs plus 70 authored tasks, 1,000 steps from the cycle-11 best checkpoint) is
the first cycle whose resumed learning rate matched the configured base after
the scheduler fix, but it regressed every held-out split: HumanEval 7 → 3 of 164
at step 5,500 and 5 of 164 at step 6,000, authored 4 → 4 and 3 of 48, MBPP
name-agnostic 2 → 0 of 90, visible suite 11 → 7 and 8 of 302 strict. The frozen
benchmark reached 3/39 at step 5,500 with syntax 97.44% (38/39, a new high) and
fell to 1/39 at the step-6,000 checkpoint that the instruction-loss selection
picked. The renamed-name pairs taught a snake_case prior that rewrites names
recalled from pretraining — MBPP/511 now emits `min_sum` where the tests call
`find_Min_Sum` — so the name data traded held-out behaviour for instruction
loss. Instruction validation loss set a new low (0.977716) at the checkpoint with
the worst functional result, which makes instruction loss an invalid selection
metric for this objective.

Cycle 13 tested capacity instead of data: a fresh 64,654,080-parameter model
(12 layers, hidden 640, 10 heads, FFN 2,560) pretrained on corpus v11 for
88,869,647 tokens (3.10 epochs, validation loss 3.237 → 2.270) and then
instruction-tuned for 2,000 steps (validation loss 2.266826, instruction
2.006800). Four checkpoints (steps 500, 1,000, 1,500, 2,000) were decoded on
the frozen benchmark and executed in the sandbox: 0, 1, 1 and 1 of 39, with
syntax 43.59%, 71.79%, 71.79% and 87.18%. The step-2,000 checkpoint scored
2/302 strict (0.66%) with 82.45% syntax on the visible suite, against 11/302
and 93.05% for the 29.7M cycle 11. The capacity experiment therefore closed the
parameter-count route at this data scale: 88.9M tokens is 1.37 tokens per
parameter and corpus v11 (28.7M tokens) has no more unique text to add, while
validation and instruction loss kept falling without functional gains. Full
detail: `docs/PHASE_7_CYCLE13_REPORT.md`.

All completion-mode benchmark tasks now generate valid code (3/3 in v8, v9 and
c9) after the trailing-newline fix; before the fix none of them did. Their
failures are semantic (`py-basic-003` returns a nonsense list for "last item",
`py-cond-003` returns the number instead of a parity result). `py-nl-003`
returned `number == 0` for "even" in v8 and now returns `number % 2 == 0` and
passes.

## Functional development split (254 held-out tasks)

| Checkpoint | MBPP strict | MBPP name-agnostic | HumanEval canonical (verbatim prompt) | HumanEval canonical (trailing newline stripped) |
|---|---|---|---|---|
| IFT v6 @7000 | 0/90 (syntax 89.76%) | — | — | — |
| IFT v7 @10000 | 0/90 (syntax 84/90 = 93.33%) | 0/70 aliased candidates | 0/164; 161 zero-token EOS | not re-scored (harness predates the fix) |
| IFT v8 @1000 | not re-measured | not re-measured | 0/164; 158 zero-token; syntax 96.95% is EOS-dominated | 4/164 (2.44%), 0 zero-token, syntax 82.93%, 58.4 tokens |
| IFT v9 @2500 | not re-measured | not re-measured | not re-measured | 4/164 (2.44%), 0 zero-token, syntax 88.41%, 47.6 tokens |
| IFT v8 @1000, corrected harness | 1/90 (syntax 82/90 = 91.11%) | 1/90 (1.11%) | not re-measured | 4/164 (2.44%) |
| IFT c9 @2000, corrected harness | 0/90 (syntax 86/90 = 95.56%) | 1/90 (1.11%) | not re-measured | 6/164 (3.66%), 0 zero-token, syntax 85.37%, 47.6 mean tokens |
| IFT c10 @4000, corrected harness | 0/90 (syntax 79/90 = 87.78%) | 3/90 (3.33%) | not re-measured | 5/164 (3.05%), 0 zero-token, syntax 148/164 = 90.24%, 50.2 mean tokens |
| IFT c11 @5000, corrected harness | 0/90 (syntax **86/90 = 95.56%**) | 2/90 (2.22%) | not re-measured | **7/164 (4.27%)**, 0 zero-token, syntax **151/164 = 92.07%**, 41.2 mean tokens |
| IFT c12 @5500, corrected harness | 0/90 (syntax 86/90 = 95.56%) | 0/90 (0%) | not re-measured | 3/164 (1.83%), 0 zero-token, syntax 143/164 = 87.20%, 48.2 mean tokens |
| IFT c12 @6000, corrected harness | 0/90 (syntax 83/90 = 92.22%) | 0/90 (0%) | not re-measured | 5/164 (3.05%), 0 zero-token, syntax 145/164 = 88.41%, 45.4 mean tokens |

The cycle-10 row is scored inside the 302-task visible held-out suite, which
contains exactly the same MBPP and HumanEval records (identical prompts and
tests) plus 48 visible authored tasks, so it is directly comparable to the
cycle-9 rows. In the same run the 48 visible authored tasks scored 2/48 (4.17%)
strict, 44/48 syntax-valid (91.67%); the two passes are `auth-v1-f19` (algorithms)
and `auth-v1-d04` (debugging). Overall the visible suite is 7/302 (2.32%) strict
and 10/302 (3.31%) name-agnostic, with failure stages 261 test / 31 parse /
2 exec / 1 timeout. The 20 hidden tasks were not executed.

Cycle 11 is scored the same way: the 48 visible authored tasks are 4/48 (8.33%)
strict at 44/48 syntax (91.67%), passes `auth-v1-f19`, `auth-v1-d04`,
`auth-v1-a31` and `auth-v1-e12`. Overall the visible suite is 11/302 (3.64%)
strict and 13/302 (4.30%) name-agnostic at 93.05% syntax, with failure stages
267 test / 21 parse / 3 exec. Parse failures fell from 31 to 21 and the HumanEval
mean answer length fell from 50.2 to 41.2 tokens, which matches the compact-pair
part of corpus v10. The 20 hidden tasks were again not executed.

Cycle 12 is scored the same way. At step 5,500 the 48 visible authored tasks are
4/48 (8.33%) strict at 47/48 syntax (97.92%) and 55.2 mean tokens; at step 6,000
they are 3/48 (6.25%) at 46/48 (95.83%) and 51.9 mean tokens. Overall the visible
suite is 7/302 (2.32%) strict and 7/302 name-agnostic at 91.39% syntax at step
5,500 (stages 266 test / 26 parse / 2 exec / 1 timeout), and 8/302 (2.65%) strict
and agnostic at 90.73% at step 6,000 (263 test / 28 parse / 2 exec / 1 timeout).
The 0/90 MBPP name-agnostic result removes the two cycle-11 alias passes
(`mbpp:562`, `mbpp:600`): the renamed-name pairs changed MBPP/511's output from
`factors_sum` to `min_sum`, so the alias binder no longer reaches the tested
`find_Min_Sum`. This is a name-data side effect on unseen naming conventions, not
a semantic improvement. The 20 hidden tasks were again not executed.

Cycle 9 added behaviour-stating verified pairs (name + signature + public
examples) to test whether argument binding improves. It produced the first
held-out functional gain on HumanEval since the canonical protocol was fixed
(4 → 6 of 164; `HumanEval_22/23/28/31/35/60`) and the first MBPP name-agnostic
functional pass (1/90), with MBPP syntax at 95.56%.

The MBPP scores in the last two rows use the corrected dev harness. Cycle 9
initially scored MBPP with an instruction prompt passed *without* its final
newline (the strip that is correct for raw completion prompts), which changed
the trained `### Response:\n` boundary and produced syntax 55/90 (61.11%) and
0/90 passes. A direct probe on MBPP/511 shows the stripped prompt continues as
`"\n    T = 1\ndef factors_sum(n): …"` while the kept prompt starts
`"def factors_sum(n): …"`. `scripts/evaluate_python_dev.py` now strips only
for HumanEval canonical; the defective run is retained at
`docs/evaluation/phase7_python_dev_v10_cycle9_mbpp.json`.

The name-agnostic MBPP score binds the single generated function to the name the
tests call, so naming cannot cause those failures. All 70 aliased tasks still
fail: 30 AssertionError, 33 TypeError (wrong arity/types), 4 NameError for
undefined locals, 2 RecursionError, 1 IndexError
(`docs/evaluation/phase7_python_dev_v7_mbpp_alias_execution.json`). MBPP was
re-scored for cycles 7 and 9 after the instruction-prompt newline fix (see the
last two rows of the table); cycle 8 was gated on the benchmark and HumanEval
and was not scored on MBPP.

Cycle 9's MBPP result (0/90 strict, 1/90 name-agnostic) is the first MBPP
held-out functional pass measured for this model family; cycle 6 was 0/70 and
cycle 7 is 1/90 under the corrected harness. Cycle 10 raises this to 3/90
(`mbpp:562`, `mbpp:587`, `mbpp:600`) but drops MBPP syntax from 95.56% to
87.78%, so the two additional passes are not a free gain. Cycle 11 restores MBPP
syntax to 95.56% (86/90) with 2/90 name-agnostic passes (`mbpp:562`,
`mbpp:600`), losing `mbpp:587`. Cycle 12 keeps MBPP syntax at 95.56% (86/90) at
step 5,500 and 92.22% (83/90) at step 6,000 but returns 0/90 name-agnostic
passes. Three of 90 is still not evidence of MBPP capability.

Canonical HumanEval scoring was initially dominated by an EOS-format failure:
with the prompt passed verbatim including its trailing newline, 161/164 prompts
in v7 and 158/164 in v8 produced zero tokens. The standalone trailing-newline
token is the end-of-record marker the model learned in training (P(EOS) ≈ 0.98),
so a verbatim prompt ending in `\n` reads as a completed record. After stripping
trailing newlines, all 164 prompts generate code: v8 produces 58.4 mean tokens
at 82.93% syntax, v9 produces 47.6 at 88.41% syntax, and each passes 4/164
(`HumanEval_23/28/31/35` for v8, `HumanEval_22/23/31/35` for v9); c9 produces
47.6 at 85.37% syntax and passes 6/164
(`HumanEval_22/23/28/31/35/60`). c10 produces 50.2 mean tokens at 90.24% syntax
(148/164, the highest canonical syntax measured) and passes 5/164
(`HumanEval_23/28/31/35/53`): it gains `_53` and loses `_22` and `_60`. c11
produces 41.2 mean tokens at 92.07% syntax (151/164, a new high) and passes
7/164 (`HumanEval_23/28/29/30/31/35/53`), the best canonical HumanEval result
measured. c12 produces 48.2 mean tokens at 87.20% syntax (143/164) and passes
3/164 at step 5,500, and 45.4 mean tokens at 88.41% syntax (145/164) with 5/164
at step 6,000: below c11 on both syntax and passes. The pre-fix syntax rate
(96.95% for v8) counts empty output as valid and is not comparable.
The verbatim-prompt artifacts are retained
(`phase7_python_dev_v8_he_canonical.json`), and the template-wrapped diagnostic
(3/164 for v7) is superseded by the fixed canonical protocol.

## Failure modes observed

1. **Wrong operator / logic.** v6 `py-basic-001` returns `a + b` for a function
   specified as subtraction. `py-list-001` sums even numbers instead of squaring
   them. `py-rec-001` uses a loop rather than recursion. On the held-out dev
   split, 30/70 name-agnostic MBPP tasks fail an assertion and 33/70 fail with a
   wrong-arity or wrong-type TypeError.
2. **Names are still ignored.** The instruction states the required function name
   and the model defines a different one. In cycle 7 (IFT v8) eight benchmark
   tasks fail with NameError — `py-list-002`, `py-cond-001`, `py-algo-001`,
   `py-algo-002`, `py-file-001`, `py-file-002`, `py-types-002`, `py-test-001` —
   versus seven in cycle 8 (`py-list-002`, `py-cond-001`, `py-rec-002`,
   `py-exc-002`, `py-file-001`, `py-file-002`, `py-nl-002`) and ten in cycle 9
   (`py-basic-002`, `py-list-002`, `py-cond-001`, `py-algo-002`, `py-exc-001`,
   `py-exc-002`, `py-file-002`, `py-async-001`, `py-async-002`, `py-test-001`).
   Corpus v7 added 3,442 records stating the exact name and signature; corpus v9
   added 818 pairs whose instruction states the name and signature, and name
   errors still rose. This is not a prompt-coverage gap.
   Cycle 10 has four undefined-name failures on the benchmark:
   `py-list-002` (defines `word_counts`, test asserts `counts`),
   `py-cond-001` (defines `fizzBuzz`, test calls `fizzbuzz`), `py-exc-001`
   (`items` used without definition) and `py-nl-002` (`re` used without
   `import re`). Naming failure has moved down a level: the function name is now
   copied in `py-list-002`'s sibling tasks, but container/local names and
   required imports are not.
   Cycle 11 has seven undefined-name failures — `py-list-002`, `py-cond-001`,
   `py-algo-002`, `py-file-001`, `py-file-002`, `py-async-001` and `py-test-001`
   (`unittest` never imported). Corpus v10 added 300 pairs whose instruction
   states a container name and 141 that require an import, and the response in
   every pair uses it, yet six of the seven failures are still missing *function*
   names. The container axis did not transfer; function-name copying is the
   remaining adherence defect.
   Cycle 12 has eight undefined-name failures at step 5,500 — `py-list-002`
   (`counts`), `py-cond-001` (`fizzbuzz`), `py-algo-001` (`arr`), `py-algo-002`
   (`two_sum`), `py-exc-001` (`safe_index`), `py-file-001` (`read_lines`),
   `py-file-002` (`write_lines`), `py-test-001` (`unittest`) — and seven at step
   6,000 (the same list without `py-exc-001`, plus `py-list-001` missing
   `square`). Corpus v11 added 170 pairs that rename MBPP solutions to
   snake_case and 250 that state an exact snake_case name, yet prompts whose
   names are mixed-case (`fizzbuzz`) or that never state a function
   (`py-file-001`, `py-file-002`) still fail. The name axis is not a data
   problem that more pairs solve.
3. **Hallucinated control flow.** `py-arith-001` computes a median by repeatedly
   overwriting `mid` and comparing to the list length; `py-test-001` invents
   `addCleanup(lambda: a, b)` calls and a duplicate test method.
4. **Debugging is only partly solved.** `py-debug-002` passes in cycles 5–8 but
   not in cycles 9–11; `py-debug-001` keeps the original off-by-one
   (`range(1, 10)`) in every checkpoint. Neither debug task passes in cycles 9,
   10 or 11. On the authored suite, debugging is 1/5 visible tasks
   (`auth-v1-d04`). Cycle 12 fails both debug tasks as well: `py-debug-001`
   prints `2 4 6 8` but returns `None`, and `py-debug-002` fails its assertion.
5. **Docstring/comment noise.** Earlier checkpoints emitted invented doctest
   examples; the repeated-line rate fell to 3.21% by IFT v7, the best measured.
6. **Canonical completion mode was broken by tokenization, not capability.**
   On HumanEval raw code prompts, 158/164 outputs (v8) were EOS as the first
   token. The cause was the prompt-final newline acting as an end-of-record
   marker, not missing continuation data. After stripping trailing newlines,
   164/164 prompts generate code in canonical mode. The three completion-mode
   benchmark tasks also generate valid code (3/3 in v8, v9, c9 and c10); c9 fixes
   `py-nl-003` (`return number % 2 == 0`, passes), while `py-basic-003` returns
   a nonsense list and `py-cond-003` returns the number instead of a parity
   result. Format is solved; semantics is not.

## Mastery targets

| Target | Required | Best measured | Model | Status |
|---|---|---|---|---|
| Non-empty output | ≥ 95% | 100% (39/39 benchmark, all cycles); 99.39% (163/164 HumanEval canonical, c11); 99.67% (301/302 held-out) | all | pass |
| Python syntax validity | ≥ 90% | 97.44% (38/39 benchmark, c12 @5500); 92.07% (151/164 HumanEval canonical, c11); 93.05% (281/302 held-out, c11) | c12/c11 | pass |
| Instruction adherence | ≥ 85% | 0% exact; 0/39 contained; 7 undefined-name failures on the benchmark (6 missing function names) | c11 | not met |
| Functional test pass | ≥ 70% | 12.82% (5/39 benchmark, c15); 10.26% (4/39 benchmark, c17); 2.56% (1/39 benchmark, c18); 7.69% (3/39 benchmark, c19); 4.64% (14/302 held-out name-agnostic, c15); 3.97% (12/302 held-out, c17); 3.64% (11/302 held-out, c18); 3.64% (11/302 held-out, c19); 4.27% (7/164 HumanEval canonical, c11); 3.33% (3/90 MBPP name-agnostic, c10) | c15 | not met |
| Debugging/completion | strong | 0/2 debugging benchmark tasks (all cycles); 1/5 authored debugging tasks; 1/3 completion benchmark; 7/164 HumanEval canonical | c11 | not met |
| No serious regression | no regression | cycle 15 is the first token-budget cycle to improve both functional measures: benchmark 3 → 5 of 39 and held-out 12 → 13 of 302 (name-agnostic 14 of 302), with the lowest validation loss of any cycle (SFT 1.258183); cycle 16 (15,000 more pretraining steps plus continuation-shifted SFT) regressed benchmark 5 → 3 of 39 and held-out 13 → 9 of 302, so it was not promoted; cycle 17 (4,500-step SFT extension on the cycle-15 mixture) reached the lowest validation loss yet (1.250435) and the highest benchmark syntax rate (94.87%) but still slipped to 4 of 39 and 12 of 302, trading py-basic-001 and py-list-003 for py-cond-002, so validation loss no longer predicts functional gain; cycle 18 (corpus v12, 1,750 task prompts rewritten to name the verified function) reached the second-lowest validation loss (1.263002) yet scored 1 of 39 and 11 of 302 — syntax fell to 87.18% and contained-name adherence stayed 0 of 39, so exact-name prompts did not transfer and the cycle was not promoted; cycle 19 (SFT LR halved to 1e-4 on corpus v11) produced the smoothest curve so far (no re-warmup spike, final val 1.254196) and held benchmark syntax at 92.31% but scored 3 of 39 and 11 of 302 (name-agnostic 11 of 302, no MBPP alias pass), so it was not promoted; earlier history: cycle 11 improved every held-out split and repetition while the frozen benchmark fell from 3 to 2 of 39; cycle 12 regressed every held-out split (HumanEval 7 → 3/5 of 164, MBPP alias 2 → 0 of 90, suite 11 → 7/8 of 302) while reaching 3/39 and a new benchmark syntax high; cycle 13's 64.7M model scored 0–1/39 and 2/302, below both, so it was not promoted; no historical checkpoint was overwritten or deleted | cycle 15 | partial |

## Plateau and bottleneck analysis

Instruction validation loss fell monotonically across the extensions
(1.0999 → 1.0478 → 1.0251 → 1.0226), and syntax validity rose to 94.87%, but
functional pass rate stayed at 3–4 of 39 (7.7–10.3%) and, until cycle 9, never
exceeded 4/164 on HumanEval. The model is becoming better at producing
well-formed Python in the response template without becoming better at solving
the specified task. The measured bottleneck is therefore not syntax, EOS
behaviour, continuation formatting, or template mismatch: each of those improved
substantially and functional performance did not move.

1. **Objective misalignment.** Next-token loss on repository-style instruction
   data rewards copying plausible code and docstrings. It does not reward exact
   function names, argument order, edge-case handling, or algorithmic
   correctness — the things the benchmark tests.
2. **Data distribution.** The instruction pool (46,271–48,918 records across
   corpora v5–v8) is dominated by repository/docstring-derived code. There are
   very few short, execution-verified task→solution pairs of the kind the
   benchmark uses. Increasing the instruction share (v5) and adding code replay
   (v6) changed style metrics but not semantics.
3. **Capacity vs tokens cannot be separated yet.** The model has seen 31.9M
   pretrain + 12.6–43.4M fine-tune tokens with 29.7M parameters. This is far
   below compute-optimal for the parameter count, but the plateau at fixed data
   suggests data quality/objective is the nearer constraint than raw token
   count.
4. **Validation loss is a poor model-selection metric.** The lowest
   instruction-loss checkpoint (v6, 1.0251) had the best syntax of its time but
   not the best functional result, and cycle 7 reached the best syntax at a
   higher instruction loss. Cycle 10 makes the divergence unambiguous: it holds
   the lowest instruction validation loss measured in the project (0.992394,
   vs 1.011471 for cycle 9) and its functional results are statistically
   indistinguishable from cycle 9 (3/39 frozen, 5/164 vs 6/164 HumanEval,
   3/90 vs 1/90 MBPP name-agnostic). Selection on held-out functional data is
   therefore required; the current pipeline still selects on instruction loss.
5. **Verified short-task pairs transfer weakly.** Adding 871 verified MBPP tasks
   at a 20% share (cycle 6) produced 0 functional passes on 70 held-out MBPP
   tasks even with naming removed, and no benchmark gain. Cycle 9 added 818
   behaviour-stating pairs (name, signature, public examples) at a 20% share and
   moved held-out HumanEval from 4 to 6 of 164 and MBPP from 0 to 1 of 90
   (name-agnostic), but the frozen benchmark moved from 4 to 3 of 39. The
   effect is real but small; the pairs are roughly 180 epochs over ~2,500
   records, so repetition is not the missing ingredient.
6. **The completion-format gap was real but shallow.** Bare-code continuation
   produced immediate EOS on 158/164 HumanEval prompts, and corpus v6/v8 added
   7,625 + 9,272 continuation records. The immediate cause turned out to be the
   prompt-final newline token, not missing data: after the template fix, cycle 7
   generates 164/164 completions without any change to the weights. Continuation
   data at a 0.45 share raised canonical syntax a further 5.5 points (cycle 8)
   but cost 10.3 points of instruction syntax and half the benchmark functional
   passes. Formatting is cheap to move; semantics is not.
7. **Name adherence is not fixed by name-bearing data.** Corpus v7 added 3,442
   instruction records stating the exact function name and signature, and the
   NameError count did not fall (7 → 8 in cycle 7, 7 in cycle 8). The model has
   the name in context and still emits a different `def`. This points at
   copying/instruction-following capacity or optimisation, not prompt coverage.
8. **The remaining failures are behavioural.** 30/39 benchmark tasks in cycle 7
   pass syntax and fail the behaviour tests; the same is true of 130/164
   HumanEval tasks. 33/70 name-agnostic MBPP tasks fail with wrong arity or
   types, which is argument-binding, not naming. Next-step data must pair short
   behavioural specifications with verified solutions and with negative
   examples, not add more repository-style code.
9. **Cycle 9 is a directional signal, not a breakthrough.** A 1,000-step
   continuation on corpus v9 raised held-out HumanEval functional from 4 to 6
   of 164 and MBPP syntax to 95.56%, with MBPP at 1/90 name-agnostic. Benchmark
   syntax recovered 7.7 points over cycle 8 but stayed below cycle 7, and
   NameErrors rose. With one validation point and 1,000 steps, this cannot
   separate a mixture effect from checkpoint noise. The next cycle must test
   whether the gain grows with steps, with multiple validation points and a
   functional gate.
10. **The cycle-9 gain was not step-limited.** Cycle 10 trained the same mixture
    for 3,000 further steps with two validation points and a functional gate.
    Instruction validation loss improved (1.015222 → 0.992394) and canonical
    HumanEval syntax rose to 90.24%, but functional results moved by ±1–2 tasks
    (HumanEval 6 → 5 of 164, MBPP 1 → 3 of 90, frozen benchmark 3 → 3 of 39).
    Two cycles, 4,000 steps and ~11.6M tokens produced no functional gain beyond
    cycle 9. The remaining constraint is not step count, mixture share, syntax or
    formatting. The concrete residue is behavioural: variable/container naming,
    missing imports, missing edge cases and truncated or non-terminating
    implementations.
11. **A second, independent suite confirms the low baseline.** The 302 visible
    held-out tasks score 7/302 strict (2.32%) and 10/302 name-agnostic (3.31%),
    consistent with 3/39 and 5/164 on the older splits. The 48 authored tasks are
    the hardest measured set (2/48), with zero passes in fundamentals (0/10),
    functions (0/7), engineering (0/8) and OOP (0/4). This is the first
    independent confirmation that the low rate is not an artefact of MBPP or
    HumanEval prompt style.
12. **Adherence data moved every held-out split but not the frozen benchmark.**
    Cycle 11 trained on corpus v10 — 141 import-adherence, 300 container-name
    adherence and 68 compact authored pairs — for 1,000 steps. HumanEval 5 → 7 of
    164, authored 2 → 4 of 48, MBPP syntax 87.78% → 95.56%, visible suite 7 → 11
    of 302 strict, parse failures 31 → 21, repetition-free to 89.74%, while the
    frozen benchmark moved 3 → 2 of 39. Either the 39 benchmark tasks are
    dominated by behaviours the new pairs do not cover (function-name copying,
    recursion, exception construction), or the effect is noise at this sample
    size. Both readings rule out "more of the same adherence data" as the next
    lever.
13. **Resumed runs silently ignored `--learning-rate`.** `LambdaLR` adopts
    `initial_lr` from the resumed optimizer state, so cycle 11 ran the
    checkpoint's 1.5e-4 instead of the requested 3.5e-4 (measured 3.0309e-5 at
    step 4,020, decaying to zero at 5,000). Fixed in
    `scripts/train_python_specialization.py`; cycle 11 is therefore a low-LR
    continuation, which is a plausible reason it preserved prior capability while
    moving syntax and formatting.
14. **The configured learning rate now runs, and it exposed selection, not a
    capability gain.** Cycle 12 resumed at the configured 3.5e-4 (measured
    4.786e-5 at step 5,200, exactly `3.5e-4 × 800 / 5,850`) and reached the
    highest benchmark syntax measured (97.44%) and the strongest repetition
    metrics (92.31% repetition-free, 2.23% repeated-line rate), but every
    held-out split fell (HumanEval 7 → 3 of 164, MBPP alias 2 → 0 of 90, suite
    11 → 7 of 302). Its best-instruction-loss checkpoint (step 6,000) was its
    worst functional checkpoint (1/39). At 29.7M parameters after 12 cycles and
    23.0M cumulative fine-tune tokens, the data lever is exhausted: syntax and
    formatting are solved (91–97%), and behaviour is flat at 2–8%. The remaining
    hypotheses were model capacity and the training objective, not corpus volume.
15. **Capacity at the current data scale is not the lever either.** Cycle 13's
    64,654,080-parameter model was pretrained for 88.9M tokens (1.37 per
    parameter, 3.10 epochs) and instruction-tuned for 2,000 steps. Validation
    loss fell to 2.269935 (pretrain) and 2.266826 (SFT), yet the four SFT
    checkpoints scored 0–1/39 on the frozen benchmark (syntax 43.6–87.2%) and
    the step-2,000 checkpoint scored 2/302 with 82.45% syntax. Both the data
    lever and the parameter lever are therefore closed at the corpus size this
    program can build. The open hypotheses are the training objective and
    data scale (an order-of-magnitude larger unique corpus), not another
    same-corpus run.

## Decision

Cycle 7 tested the two hypotheses left by cycle 6, and cycle 8 tested whether
more continuation data would help:

1. **Completion formatting was a tokenization defect, not a data gap.** The
   trailing-newline token is the end-of-record marker (P(EOS) ≈ 0.98), and the
   BPE merge hides that token at a true continuation boundary in training.
   Stripping prompt-final newlines in both evaluators took zero-token HumanEval
   outputs from 158/164 to 0/164 and completion-mode benchmark syntax from
   invalid to 3/3, with no weight change. This was the correct fix; adding
   continuation data was not required for it.
2. **Name adherence did not improve with name-bearing data.** Corpus v7 added
   3,442 records that state the exact name and signature; benchmark NameErrors
   stayed at 7–8 and no benchmark showed new name copying.
3. **A continuation-heavy mixture is a net loss.** Cycle 8 (continuation share
   0.45, corpus v8) raised canonical HumanEval syntax to 88.41% but dropped
   benchmark syntax from 94.87% to 84.62% and functional passes from 4/39 to
   2/39. Cycle 8 was stopped at 3,000 of 3,500 steps when pagefile growth under
   training memory pressure left 5.2 GB free; all five checkpoints were verified
   loadable and nothing was corrupted or deleted.

The best measured system remains **cycle 7 IFT v8 `checkpoint_best_step_00001000.pt`**
(`2690e5ab9b017cdd`): 94.87% benchmark syntax, 4/39 functional, 100% benchmark
and HumanEval non-empty, 4/164 HumanEval functional, 64.10% repetition-free
tasks with a 6.77% mean repeated-line rate. It is the reference for the next
cycle.

Cycle 9 resumed that checkpoint on corpus v8-derived corpus v9 with instruction
0.55 / continuation 0.15 / task pairs 0.20 / code 0.10 and 818 behaviour-stating
verified pairs. It ran 1,000 steps and reached instruction validation loss
1.011471. Results: benchmark syntax 92.31% (36/39), functional 3/39; HumanEval
canonical 6/164 (3.66%) at 85.37% syntax; MBPP 1/90 name-agnostic at 95.56%
syntax. The gate (functional above 4/39 **without** syntax below 94.87%) is not
met, so no checkpoint was promoted.

Cycle 10 resumed that checkpoint on corpus v9 for 3,000 further steps (global
5,000) with validations at 3,000 and 4,000. It reached instruction validation
loss 0.992394 at step 4,000 — the lowest measured — and canonical HumanEval
syntax 90.24%, but functional results did not improve: frozen benchmark 3/39,
HumanEval 5/164, MBPP 3/90 name-agnostic, held-out suite 7/302. The gate is not
met, so no checkpoint was promoted to best-functional. The evidence now rules
out step count and mixture share as the binding constraint at 29.7M.

Cycle 11 changed the data and the selection rule, not the schedule:

1. variable/container-name adherence pairs (instruction states the container
   name and the response uses it);
2. import-completeness pairs (`re`, `math`, `collections`, `heapq`);
3. short complete implementations that fit inside 140 tokens, to reduce the
   31/302 parse failures caused by truncation;
4. replay of the authored fundamentals (0/10) and functions (0/7) categories as
   new, non-benchmark examples;
5. checkpoint selection on a held-out functional subset instead of instruction
   validation loss.

Cycle 11 executed items 1–3 (141 import, 300 container-name, 68 compact authored
pairs, 1,000 steps) and left items 4–5 open. Results: every held-out split
improved and the frozen benchmark fell to 2/39, so at 29,676,544 parameters the
data/objective path has produced one consistent, small held-out gain without a
benchmark gain, and container-name adherence did not transfer.

Cycle 12 executed items 1–3 and 5 (170 renamed-name, 250 exact-name, 141
strict-import and 70 authored pairs; 1,000 steps at 3.5e-4 with the LR fix) and
partially item 4: both step 5,500 and step 6,000 were evaluated on the benchmark
and the 302-task suite, but promotion would still have needed a frozen-benchmark
functional gain, which did not occur. The frozen benchmark reached 3/39 (syntax
97.44%) at step 5,500 and 1/39 at the instruction-loss-selected step 6,000, and
the held-out suite fell to 7/302 and 8/302. No checkpoint was promoted; the
cycle-7 checkpoint `2690e5ab9b017cdd` remains best-functional at 4/39.

The data-side lever is therefore closed at 29,676,544 parameters. Cycle 13 then
tested the capacity hypothesis with a fresh 64,654,080-parameter decoder
(12 layers, hidden 640, 10 heads, FFN 2,560, tied embeddings, no external
weights). It was pretrained on corpus v11 for 88,869,647 tokens (1.37 tokens per
parameter, 3.10 epochs; validation loss 3.237 → 2.270 after an initial launch was
cut at step 6,380 and a wrong-dataset resume was discarded) and then
instruction-tuned for 2,000 steps (validation loss 2.266826, instruction
2.006800). Four checkpoints were decoded and executed: 0, 1, 1 and 1 of 39 on
the frozen benchmark, syntax 43.59–87.18%, and 2/302 with 82.45% syntax on the
visible suite. This closes the parameter-count route at the current data scale:
the corpus has no more unique tokens to supply, and both validation and
instruction loss fell while functional results did not improve. Details:
`docs/PHASE_7_CYCLE13_REPORT.md`.

No production-readiness claim is made. The best measured frozen-benchmark
functional pass rate is 4/39 (10.26%, cycle 7), the best benchmark syntax is
97.44% (38/39, cycle 12 @5500), the best HumanEval canonical result is 7/164
(4.27%, cycle 11), the best MBPP name-agnostic result is 3/90 (3.33%, cycle 10),
and the best held-out-suite result is 11/302 strict / 13/302 name-agnostic
(cycle 11).

## Limitations

- 39 benchmark tasks, 2–3 per category; category rates are not statistically
  strong and one task changes the rate by ~2.6 points.
- MBPP prompts do not state the required function name, so strict MBPP scoring
  measures naming as well as semantics; the name-agnostic aliased score (single
  generated function bound to the tested name) isolates semantics and is
  reported alongside.
- HumanEval canonical scoring is the standard raw-completion protocol with one
  documented deviation: trailing newlines are stripped from the prompt to match
  the training tokenization. Results before that fix (including the 96.95%
  syntax figure) are retained for provenance but are not comparable, because
  empty completions were counted as syntactically valid. The template-wrapped
  diagnostic from earlier cycles is not comparable to published HumanEval
  numbers and is superseded by the fixed canonical protocol.
- MBPP was re-scored for cycles 7 and 9 only after the instruction-prompt
  newline defect was fixed; the earlier cycle-6 result (0/70 name-agnostic,
  84/90 syntax) was produced before the strip was introduced and is comparable.
  Cycle 8's MBPP was never scored.
- Cycle 9 completed one 1,000-step continuation with a single validation point,
  so its checkpoint is selected on instruction validation loss and its
  HumanEval/MBPP gains (4 → 6 of 164; 0 → 1 of 90) are small-sample changes.
- Cycle 10 selected step 4,000 on instruction validation loss; step 5,000 was
  written as a final checkpoint without a validation pass. All cycle-10 numbers
  are single greedy samples, and differences of one or two tasks on 39/90/164
  task suites are not statistically meaningful.
- Cycle 11 has a single validation point (step 5,000) and a single greedy sample
  per task. Its held-out gains (+2 HumanEval, +2 authored, +4 suite tasks) and
  its frozen-benchmark loss (−1 task) are both inside the noise of these suite
  sizes; they are reported as directional, not significant.
- Cycle 11's effective learning rate was 1.5e-4, not the configured 3.5e-4,
  because the resumed optimizer state carried `initial_lr`; the trainer was
  fixed afterwards, and cycle 12 measured the configured schedule
  (4.786e-5 at step 5,200 for a 3.5e-4 base).
- Cycle 12 has two greedy checkpoints (steps 5,500 and 6,000) but one sample per
  task each, and its held-out regression (−4 HumanEval, −2 MBPP alias, −4 suite
  tasks at step 5,500) is of the same order as the cycle-11 gain it reverses.
  Neither is statistically significant at these suite sizes; both are reported
  as directional.
- Cycle 12's renamed-name data changed behaviour on unseen naming conventions
  (MBPP/511 emits `min_sum` for `find_Min_Sum`), so strict MBPP and benchmark
  scores understate semantic ability that the alias score also fails to recover
  after this cycle. The alias score is not a clean semantics metric once a name
  prior is installed.
- Cycle 13's 64.7M model saw 88,869,647 pretraining tokens — 1.37 tokens per
  parameter and 3.10 epochs of the only 28.7M-token corpus available. That is far
  below the ~20 tokens per parameter used to size compute-optimal training, so
  the 0–1/39 result closes "more parameters at this token budget", not "more
  parameters" unconditionally. A fair capacity test would need a corpus roughly
  an order of magnitude larger and 15–30 hours of pretraining.
- Cycle 13 evaluated four greedy checkpoints (steps 500, 1,000, 1,500, 2,000) on
  the frozen benchmark but only the step-2,000 checkpoint on the 302-task suite.
  The 64.7M SFT artefacts (nine 776 MB checkpoints) were retained after the
  cycle; the owner-authorized prune removed 197 superseded 29.7M checkpoints
  (36,815 MB) and no datasets, logs, reports or evaluation outputs.
- The authored 48-task subset was measured in cycles 10 and 11 (2/48 and 4/48);
  its category rates are a baseline in progress, not a trend, and the 20 hidden
  tasks remain unmeasured.
- Five frozen benchmark tasks are not solvable from their instructions as
  written: `py-list-002` (asserts a variable named `counts` that the prompt never
  mentions), `py-exc-002` (`parse_int`), `py-file-001` (`read_lines`),
  `py-file-002` (`write_lines`) and `py-async-002` (`main`) never state the
  identifier their tests require; `py-test-002` asks for `is_even` while the test
  expects a pytest function `test_is_even`. The suite is frozen and unchanged, so
  these are reported as failures. They cap a general model at 33–34/39 unless the
  suite is revised or scored name-agnostically at owner direction.
- Disk headroom at the end of cycle 11 is 12.63 GB. WSL2's virtual disk is
  sparse: it grows while the sandbox runs and is released when the distro stops,
  so free space fluctuates by several GB during evaluation. No historical
  dataset, checkpoint or report was deleted; 3.0 GB of WSL pip cache and the
  editor cache were cleared and the distro was made sparse.
- Cycle 8 stopped at 3,000 of 3,500 steps because of system-drive pressure from
  Windows pagefile growth, so its result is a checkpoint at step 2,500, not a
  completed run.
- Functional tests check the behaviour stated in each prompt; alternative valid
  designs that rename unnamed helpers can fail.
- Greedy decoding only; no sampling, reranking, or self-consistency.
- This report measures one 29M scratch model family at one point in its
  training; it is not a claim of production readiness.
