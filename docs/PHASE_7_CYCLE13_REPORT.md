# Phase 7 — Python Specialization, Cycle 13

The capacity experiment: a fresh 64,654,080-parameter decoder trained on corpus
v11, then instruction-tuned with the v11 mixture. It did not beat the 29.7M
family. The four instruction-tuned checkpoints scored 0, 1, 1 and 1 of 39 on
the frozen benchmark and the best held-out result was 2/302, against 4/39 and
11/302 for the 29.7M model. No promotion.

## Objective

Cycles 9–12 exhausted the data-side levers at 29,676,544 parameters: twelve
corpus versions (v4–v11) peaked at 4/39 on the frozen benchmark and 11/302 on
the held-out suite, while syntax reached 97.44%. Cycle 13 tested whether
parameter count was the binding constraint, using the same corpus and mixture
under the same evaluation protocol.

## Model

| Field | Value |
| --- | --- |
| Parameters | 64,654,080 |
| Config | `configs/model/phase7_python_64m_ctx512.json` |
| Layers / heads / hidden / FFN | 12 / 10 / 640 / 2,560 |
| Context | 512 |
| Embeddings | tied, bias true |
| Initialisation | fresh random (seed 9091); no external weights |
| Tokenizer | `phase7-8k-v1`, 8,192-token byte-level BPE |

## Pretraining

Three launches were needed. The first (`phase7-python-cycle13-64m-pretrain-0a24dbfa9941`)
was running at batch 8, 16,000 steps and stopped silently at step 6,380
(8,566,680 tokens) when its session-level background process was terminated. It
was resumed from its step-4,000 best checkpoint as a detached process into
`phase7-python-cycle13-64m-pretrain-resume-ec25b5cb8e2c`.

The resumed run's first launch was configured without `--dataset-dir`, so it
fell back to corpus v3 (62,984 records, 6.6M tokens per epoch, no task pairs).
The run log showed the wrong `train_records` and `pool_sizes`; the process was
killed at step ~1,000, the run directory (metrics only) was deleted, and it was
relaunched against corpus v11 (138,062 records, 28,689,226 tokens per epoch).

At 16,000 steps the model had seen 21,555,267 tokens and validation loss was
3.236959. An instruction-tuned probe from that checkpoint scored 0/39 on the
frozen benchmark with 43.6–51.3% syntax — the same 0/39 failure the 6.9M model
showed when undertrained, and evidence that 0.33 tokens per parameter is not a
test of capacity. Pretraining was therefore extended by 50,000 steps at 3e-4,
batch 8.

| Stage | Steps | Tokens seen | Validation loss | Instruction val. loss | Probe non-empty | Probe immediate EOS | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fresh launch (cut) | 6,380 / 16,000 | 8,566,680 | — | — | — | — | — |
| Resume to 16,000 | 16,000 | 21,555,267 | 3.236959 | 3.199318 | 1.0 | 0.0 | 2,161 s |
| Extension | 66,000 | 88,869,647 | 2.269935 | 2.105923 | 1.0 | 0.0 | 8,466 s |

The extension brought the run to 88,869,647 tokens, 3.10 epochs of corpus v11 in
total. Validation loss at the two validation points was 2.942557 (step 33,000)
and 2.269935 (step 66,000).

Checkpoint: `checkpoint_best_step_00066000.pt`, 776,045,251 bytes, SHA-256
`7f631083ded72f172aaf646c8dec843783d19b8d3cff9f88f4b2d1c1bad243a9`.

## Instruction fine-tune

Run `phase7-python-cycle13-64m-sft-v11-084cfaf604c7`, initialised from the
66,000-step pretrain checkpoint.

| Field | Value |
| --- | --- |
| Steps | 2,000 |
| Batch | 8 |
| Learning rate | 2.5e-4 base, 150 warmup |
| Shares | instruction 0.55, continuation 0.15, task 0.20, code 0.10 |
| Tokens | 3,908,651 |
| Elapsed | 646.44 s |
| Validation loss | 2.266826 (step 2,000) |
| Instruction validation loss | 2.006800 (step 2,000) |
| Probes | non-empty 1.0, immediate EOS 0.0, mean 55.88 tokens |
| VRAM | 7,096 MB reserved, 1,145 MB allocated |

Validation was monotonic: 2.399752 / 2.349996 / 2.300996 / 2.266826 at steps
500 / 1,000 / 1,500 / 2,000; instruction loss 2.200643 / 2.117281 / 2.049092 /
2.006800.

Checkpoints (776 MB each):

| File | Step | SHA-256 |
| --- | ---: | --- |
| `checkpoint_best_step_00000500.pt` | 500 | `0f290dd524e65f3de42a60aae04e9aac0cfccca882229d2dcd1146172924d9b2` |
| `checkpoint_best_step_00001000.pt` | 1,000 | `8e48aac9feeeb4b5aecdbc5dbd50b5e5aa3b7e2c37763431c90229b5f30a4320` |
| `checkpoint_best_step_00001500.pt` | 1,500 | `e4b58cd59308a33b206b6ab1a9206f68bfbc06f93755d4a3ba4f92b9d67f85b8` |
| `checkpoint_best_step_00002000.pt` | 2,000 | `41cb08ca7413663a7402307fcdea10071ce85f3145a1f7f95ce511bf21384798` |

## Frozen benchmark (39 tasks)

Greedy decoding, repetition penalty 1.1, 140-token budget, every completion
executed in the WSL2 sandbox.

| Checkpoint | Non-empty | Syntax | Functional | Mean tokens | Stages (test / exec / parse) |
| --- | ---: | ---: | ---: | ---: | --- |
| 64.7M @500 | 100% | 43.59% | 0/39 = 0.00% | 79.05 | 16 / 2 / 21 |
| 64.7M @1000 | 94.87% | 71.79% | 1/39 = 2.56% | 60.67 | 25 / 3 / 10 |
| 64.7M @1500 | 100% | 71.79% | 1/39 = 2.56% | 51.03 | 24 / 3 / 11 |
| 64.7M @2000 | 100% | 87.18% | 1/39 = 2.56% | 49.69 | 30 / 3 / 5 |
| 29.7M cycle 7 (reference) | 100% | 94.87% | 4/39 = 10.26% | 44.0 | 32 / 3 / 2 |
| 29.7M c12 @5500 (reference) | 100% | 97.44% | 3/39 = 7.69% | 38.33 | 32 / 3 / 1 |

The passing task differs per checkpoint: `py-rec-001` at step 1,000,
`py-nl-001` at steps 1,500 and 2,000, none at step 500. Step 1,000 also
produced 5.13% immediate EOS, the only checkpoint in this family to do so.
Syntax rises with training but stays 7–54 points below the 29.7M family, and
parse failures fall from 21 to 5.

## Held-out suite (302 visible tasks)

Greedy decoding, repetition penalty 1.1, canonical HumanEval prompts.

| Checkpoint | Strict | Name-agnostic | Syntax | MBPP 90 | HumanEval 164 | Authored 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64.7M @2000 | 2/302 = 0.66% | 2/302 = 0.66% | 82.45% | 0/90 | 1/164 | 1/48 |
| 29.7M cycle 11 | 11/302 = 3.64% | 13/302 = 4.30% | 93.05% | 0/90 | 7/164 | 4/48 |
| 29.7M c12 @5500 | 7/302 = 2.32% | 7/302 = 2.32% | 91.39% | 0/90 | 3/164 | 4/48 |

The 64.7M model loses 5.5× the functional passes and 10.6 syntax points against
cycle 11 on the same 302 tasks.

## Failure analysis

1. **Capacity was tested at the wrong token budget.** 88,869,647 pretrain
   tokens is 1.37 tokens per parameter and 3.1 epochs of the only corpus this
   project has (28.7M tokens). The 29.7M model received several times that
   ratio. A 64.7M model is not expected to match a well-trained half-size model
   at this budget; the result rules out "more parameters at equal tokens" as a
   lever, not "more parameters" in general.
2. **Validation and instruction loss improved while functional results did
   not.** Validation loss fell 3.237 → 2.270 and instruction loss 3.199 →
   2.007 across pretraining-plus-SFT; functional stayed at 0–1/39. Cycle 12
   already showed instruction loss is not a functional proxy; cycle 13 shows the
   same for validation loss across scales.
3. **Truncation, not only semantics.** 30 of 38 benchmark failures at step
   2,000 are test failures (wrong or missing function), 5 are parse failures and
   3 are exec errors. The 29.7M c12 @5500 had 32 test / 3 exec / 1 parse, so the
   failure mix is similar; the 64.7M model simply misses the correct function
   more often.
4. **SFT cannot repair an undertrained base.** The first probe SFT from the
   16k checkpoint produced 0/39 with 43.6–51.3% syntax; the final SFT from 66k
   produced 1/39 with 87.18% syntax. Instruction tuning raised surface validity
   but not semantics, consistent with cycles 9–12.

## Decision

- **No promotion.** The best functional checkpoint remains cycle 7
  `checkpoint_best_step_00002690.pt` (`2690e5ab9b017cdd…`) at 4/39; best suite
  remains cycle 11 at 11/302; best syntax remains c12 @5500 at 97.44%.
- **The capacity route is closed at this data scale.** The binding constraint is
  unique pretraining data, not parameters. Corpus v11 is 28.7M tokens; scaling
  to 64.7M parameters requires roughly 10–20× more unique tokens (Chinchilla
  ratio), which twelve corpus cycles did not produce. Repeating the same 3
  epochs more times adds no new information. A further capacity test would need
  a corpus an order of magnitude larger and ~15–30 hours of pretraining, which
  is a different project scope.
- **Do not run another larger model this cycle.** The next productive step is
  on the 29.7M family: select checkpoints by measured functional results rather
  than validation loss (cycle 12/13 evidence), and decide the benchmark-fairness
  question the owner has not yet answered. Five frozen tasks never state the
  identifier their tests require, so the 39/39 gate is unreachable by
  construction; the feasible ceiling for a general model is 33–34/39.
- **Benchmark fairness needs an owner decision.** Recommended: keep the frozen
  suite for continuity, add a name-agnostic variant of the five under-specified
  tasks as a supplementary metric, and report both. The frozen suite has not
  been modified.

## Artifacts

- Config: `configs/model/phase7_python_64m_ctx512.json`
- Pretrain run: `studio/workspace/runs/phase7-python-cycle13-64m-pretrain-ext-904fb6892685/`
- Pretrain log: `studio/workspace/cycle13_pretrain_ext.log`
- SFT run: `studio/workspace/runs/phase7-python-cycle13-64m-sft-v11-084cfaf604c7/`
- SFT log: `studio/workspace/cycle13_sft_v11.log`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v11_cycle13_64m_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v11_cycle13_64m_step{500,1000,1500,2000}_functional.json`
- Suite: `docs/evaluation/phase7_python_heldout_v1_cycle13_c13_step2000_visible.json`
- Earlier failed probe: `studio/workspace/cycle13_sft.log` (init from the 16k checkpoint)

## Checkpoint housekeeping

At owner direction, 197 superseded checkpoints (36,815 MB) were removed from
`studio/workspace/runs/`, leaving one reference checkpoint per historical best
(cycle-7 best-functional, c9, c10, c11, c12 @5500, pretrain-v4 baseline) plus
the two 64.7M pretrain checkpoints. Free disk rose from 5 GB to 45 GB. No
dataset, log, benchmark, report or evaluation output was deleted.
