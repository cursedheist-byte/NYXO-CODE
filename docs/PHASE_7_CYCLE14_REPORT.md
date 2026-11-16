# Phase 7 — Python Specialization, Cycle 14

The token-budget experiment on the proven 29.7M architecture: 30,000 further
pretraining steps on corpus v11 (80.6M tokens) from the cycle-7 best checkpoint,
then three instruction-tuning stages to 4,500 steps. The frozen benchmark peaked
at 3/39, below cycle 7's 4/39, so no checkpoint was promoted. The 302-task
held-out suite reached **12/302 (3.97%)**, a new strict high, and the MBPP dev
split produced its first strict functional pass (1/90).

## Objective

Cycle 13 closed the parameter-count route: 64.7M parameters at 1.37 tokens per
parameter scored 0–1/39. Every 29.7M model in this program is also undertrained
relative to its size (about 43M lifetime tokens, 1.45 tokens/parameter). Cycle 14
held the architecture fixed and increased the token budget, to test whether the
data scale — not parameter count — is the binding constraint.

## Pretraining

| Field | Value |
| --- | --- |
| Run id | `phase7-python-cycle14-29m-token-budget-5bc35c09af10` |
| Init | cycle-7 best `checkpoint_best_step_00001000.pt` (`2690e5ab9b017cdd…`), weights only |
| Steps | 30,000 |
| Batch | 16 |
| Learning rate | 4e-4 base, 300 warmup, cosine to zero |
| Mixture | code 0.85 / instruction 0.15 |
| Dataset | corpus v11 (138,062 records, 28,689,226 tokens/epoch) |
| Tokens added | 80,587,337 |
| Elapsed | 6,220.65 s (1.73 h) |
| Validation loss | 1.263993 (step 30,000) |
| Instruction validation loss | 0.961185 |
| Probes | non-empty 1.0, immediate EOS 0.0, mean 63.62 tokens |

Validation fell monotonically across all twelve validation points:

| Step | 2,500 | 5,000 | 7,500 | 10,000 | 12,500 | 15,000 | 17,500 | 20,000 | 22,500 | 25,000 | 27,500 | 30,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 1.6008 | 1.5429 | 1.4761 | 1.4354 | 1.3982 | 1.3697 | 1.3414 | 1.3215 | 1.3056 | 1.2841 | 1.2714 | 1.26399 |
| Instruction | 1.2732 | 1.2214 | 1.1727 | 1.1299 | 1.0996 | 1.0697 | 1.0379 | 1.0160 | 1.0005 | 0.9829 | 0.9687 | 0.96119 |

Lifetime pretraining for this model line is about 124M tokens, or 4.2 tokens per
parameter.

Checkpoint: `checkpoint_best_step_00030000.pt`, SHA-256
`22c77412125568852feaa4e0031ea0c268eb783206c2d3ff522cc0a2eda48e54`.

## Instruction fine-tune

Three runs, each resuming the previous one with optimizer state. All use batch
16, 2.5e-4 base with 150 warmup, and the v11 mixture (instruction 0.55,
continuation 0.15, task 0.20, code 0.10).

| Run | Steps | Tokens | Validation loss | Instruction val. loss | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `phase7-python-cycle14-29m-sft-v11-9c9534f6bdfd` | 1,500 | 5,857,840 | 1.277616 | 0.947672 | 461.89 s |
| `phase7-python-cycle14-29m-sft-v11-ext-b2eb467ac652` | 3,000 | 11,723,575 | 1.262342 | 0.926918 | 447.02 s |
| `phase7-python-cycle14-29m-sft-v11-ext2-f4cbf5f76286` | 4,500 | 17,618,428 | 1.254399 | 0.914917 | 486.84 s |

Probe non-empty was 1.0 and immediate EOS 0.0 at every validation point; mean
completion length fell from 64.0 to 61.25 tokens as training progressed.

## Frozen benchmark (39 tasks)

Greedy decoding, repetition penalty 1.1, 140-token budget, every completion
executed in the WSL2 sandbox.

| Checkpoint | Non-empty | Syntax | Functional | Mean tokens | Repetition-free | Stages (test / exec / parse) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| @500 | 97.44% | 92.31% | 1/39 = 2.56% | 54.74 | 76.92% | 27 / 9 / 2 |
| @1000 | 97.44% | 97.44% | 0/39 = 0.00% | 54.92 | 84.62% | 33 / 5 / 1 |
| @1500 | 100% | 97.44% | 2/39 = 5.13% | 56.23 | 89.74% | 29 / 7 / 1 |
| @2000 | 97.44% | 92.31% | 1/39 = 2.56% | 48.08 | 82.05% | 31 / 4 / 3 |
| @2500 | 100% | 94.87% | 2/39 = 5.13% | 48.56 | 84.62% | 26 / 9 / 2 |
| @3000 | 100% | 92.31% | 3/39 = 7.69% | 48.69 | 89.74% | 28 / 5 / 3 |
| @3500 | 100% | 87.18% | 3/39 = 7.69% | 46.28 | 82.05% | 25 / 6 / 5 |
| @4000 | 100% | 89.74% | 2/39 = 5.13% | 46.38 | 87.18% | 29 / 4 / 4 |
| @4500 | 100% | 92.31% | 3/39 = 7.69% | 49.97 | 82.05% | 30 / 3 / 3 |
| 29.7M cycle 7 (reference) | 100% | 94.87% | 4/39 = 10.26% | 44.0 | — | 32 / 3 / 2 |
| 29.7M c12 @5500 (reference) | 100% | 97.44% | 3/39 = 7.69% | 38.33 | 92.31% | 32 / 3 / 1 |

Passing tasks:

| Checkpoint | Passing benchmark tasks |
| --- | --- |
| @500 | `py-algo-001` |
| @1000 | none |
| @1500 | `py-algo-001`, `py-nl-001` |
| @2000 | `py-nl-001` |
| @2500 | `py-rec-001`, `py-nl-001` |
| @3000 | `py-list-003`, `py-rec-001`, `py-algo-001` |
| @3500 | `py-list-003`, `py-rec-001`, `py-nl-002` |
| @4000 | `py-list-003`, `py-nl-001` |
| @4500 | `py-list-003`, `py-rec-001`, `py-nl-001` |

Execution failures rose from 3–5 at the pretraining scale to 3–9 after further
SFT: the model now emits more syntactically valid programs that fail at runtime
(`py-file-001`, `py-file-002`, `py-std-001`, `py-types-002`, `py-async-002`
among them). Parse failures fell to 1–5.

## Held-out suite (302 visible tasks)

Greedy decoding, repetition penalty 1.1, canonical HumanEval prompts.

| Checkpoint | Strict | Name-agnostic | Syntax | MBPP 90 | HumanEval 164 | Authored 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| @1500 | **12/302 = 3.97%** | 12/302 | 91.39% | 0/90 | 7/164 | 5/48 |
| @4500 | 10/302 = 3.31% | 11/302 | 92.72% | 1/90 | 4/164 | 5/48 |
| 29.7M cycle 11 | 11/302 = 3.64% | 13/302 | 93.05% | 0/90 | 7/164 | 4/48 |
| 29.7M c12 @5500 | 7/302 = 2.32% | 7/302 | 91.39% | 0/90 | 3/164 | 4/48 |

The step-1,500 checkpoint sets a new strict high on the visible suite (12/302)
and the joint-high on HumanEval (7/164) and authored tasks (5/48). The step-4,500
checkpoint produces the first strict MBPP pass in this program (1/90) and 11/302
name-agnostic, but loses three HumanEval passes.

## Failure analysis

1. **More pretraining tokens produced the first held-out gain since cycle 11.**
   The 302-task suite moved 11 → 12 strict and authored 4 → 5 of 48; MBPP went
   from 0 to 1 strict pass. These are single-task changes and directional only,
   but they are consistent with the token-budget hypothesis.
2. **The frozen benchmark did not follow.** It moved 2 → 3 of 39 at the best
   checkpoints, still below cycle 7's 4/39. The benchmark's 39 tasks are dominated
   by behaviours this corpus does not teach (identifier copying in prompts that
   state names, exception construction, file I/O, async).
3. **More SFT is not monotonically better.** Benchmark passes went 2 → 3 → 3 →
   3 across 1,500–4,500 steps, but suite passes went 12 → 10, and HumanEval fell
   7 → 4. The best checkpoint differs by metric, which is the same
   selection-invalidity problem seen in cycles 12–13.
4. **Functional churn is now larger than the signal.** The passing set changes at
   almost every checkpoint (`py-algo-001`, `py-nl-001`, `py-nl-002`,
   `py-rec-001`, `py-list-003` rotate). Differences of one or two tasks remain
   within noise on 39/90/164/302-task suites.
5. **Instruction validation loss is again anti-correlated with the suite.**
   The best instruction-loss checkpoint (4,500, 0.914917) scored 10/302, while
   the 1,500-step checkpoint (0.947672) scored 12/302.

## Decision

- **No promotion.** The best functional checkpoint remains cycle 7
  `checkpoint_best_step_00002690.pt` at 4/39. Cycle 14's best is 3/39.
- **Token budget is the only lever that moved a held-out metric.** Cycle 14
  added 80.6M pretraining tokens and set new highs on the 302-task strict suite,
  authored tasks and MBPP strict. The next stage continues this direction:
  cycle 15 resumes the 30,000-step pretrain checkpoint for another 30,000 steps
  (~80M tokens, lifetime ~200M, 6.8 tokens/parameter), then runs a fresh SFT and
  evaluates both the 1,500- and 3,000-step checkpoints.
- **Keep functional selection.** Benchmarks and suites disagree at almost every
  checkpoint; no checkpoint is promoted on loss alone.

## Artifacts

- Pretrain: `studio/workspace/runs/phase7-python-cycle14-29m-token-budget-5bc35c09af10/`
- Pretrain log: `studio/workspace/cycle14_pretrain.log`
- SFT: `studio/workspace/runs/phase7-python-cycle14-29m-sft-v11-9c9534f6bdfd/`, `…-sft-v11-ext-b2eb467ac652/`, `…-sft-v11-ext2-f4cbf5f76286/`
- SFT logs: `studio/workspace/cycle14_sft{,_ext,_ext2}.log`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v11_cycle14_{29m,ext,ext2}_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v11_cycle14_{29m_step500,29m_step1000,29m_step1500,ext_step2000,ext_step2500,ext_step3000,ext2_step3500,ext2_step4000,ext2_step4500}_functional.json`
- Suite: `docs/evaluation/phase7_python_heldout_v1_cycle14_c14_step{1500,4500}_visible.json`
