# NYXO-CODE — Benchmark History

**Purpose:** a permanent record of every measured benchmark result, so that
improvements and regressions are both visible over time.

**Rules**
* Only measured numbers appear here. No estimated, projected or
  "expected" scores.
* Every row names the checkpoint file and the evaluation artefact that
  produced it.
* Functional pass counts require execution evidence (the WSL2 sandbox).
  Syntax, non-empty, immediate-EOS and repetition statistics are local
  measurements and are labelled as such.
* The decoding protocol is fixed: greedy (temperature 0), BOS prepended,
  repetition penalty 1.1 applied to the prompt tokens, `max_new_tokens` 140.
  A row that used a different protocol says so.

---

## 1. The evaluation suites

| Suite | Size | Contents | Visibility |
|---|---|---|---|
| Frozen benchmark | 39 tasks / 17 categories | project-authored Python tasks | visible, frozen since cycle 1 |
| Held-out development split | 302 tasks | 48 authored + 164 HumanEval + 90 MBPP | visible to the project, never trained on |
| Hindi/Hinglish suite | 246 tasks (195 executable) | 82 authored tasks x 3 registers (English, Hindi, Hinglish), across all 15 mission languages | visible, authored before any model was evaluated on it |

**Known fairness ceiling.** Five frozen tasks (`py-list-002`, `py-exc-002`,
`py-file-001`, `py-file-002`, `py-async-002`) never state the identifier
their test requires, and `py-test-002` asks for `is_even` while its test
calls `test_is_even`. The achievable ceiling for a general model is
therefore ~33–34 of 39. Both **strict** and **name-agnostic** scores are
reported so that the effect of the ambiguity is visible rather than hidden.

**Contamination controls.** HumanEval and MBPP are never trained on. The
Phase-8 corpus applies a 4-word shingle Jaccard index against HumanEval,
the MBPP range the held-out suite uses (task ids 511–600) and the held-out
suite; **585 records** were removed on that basis during the Phase-8 corpus
build (threshold 0.35). The finished corpus was then re-scanned by an
independent implementation (`scripts/verify_corpus_contamination.py`) and
came back with **zero records at the same threshold**, recorded in
`docs/evaluation/corpus_verification.json`.

---

## 2. Phase-7 results (Python-specialisation era, 29.68M / 64.65M parameters)

All rows below are from the project's own cycle reports and evaluation
artefacts in `docs/evaluation/`.

| Run | Parameters | Frozen 39 | Held-out 302 | Syntax | Notes |
|---|---|---|---|---|---|
| corpus-v2 5M baseline | 4,935,680 | 0/25 exact, 0/12 syntax | — | 0 % | Era A |
| cycle 1 (instruct v1) | 4,935,680 | 0/54 | — | 0/5 | format contract 18.5→68.5 % |
| cycle 2 (instruct v2) | 6,901,760 | 0/54 | — | — | regression non-empty 28→40 % |
| cycle 4 (corpus v3) | 6,901,760 | **gate failed** | — | — | non-empty 60 %, immediate-EOS 28 % |
| pretrain-v4 | 29,676,544 | 1/39 | — | — | |
| ift-v4 | 29,676,544 | 3/39 | — | 87.18 % | |
| ift-v5 | 29,676,544 | 4/39 | — | 84.62 % | |
| ift-v6 | 29,676,544 | 3/39 | — | 92.31 % | |
| cycle 7 | 29,676,544 | 4/39 | — | 94.87 % | |
| cycle 9 | 29,676,544 | 3/39 | 6/164 HE, 1/90 MBPP | — | |
| cycle 10 | 29,676,544 | 3/39 | 7/302 strict, 10/302 agnostic | — | lowest instruction loss (0.992394) |
| cycle 11 | 29,676,544 | 2/39 | 11/302 strict, 13/302 agnostic | — | effective LR bug (1.5e-4) |
| cycle 12 | 29,676,544 | 3/39 @5,500 · 1/39 @6,000 | 7/302, 8/302 | 97.44 % @5,500 | **lowest-loss checkpoint was the worst functional one** |
| cycle 13 | **64,654,080** | **0–1/39** | 2/302 | — | the 64M route closed |
| cycle 14 | 29,676,544 | 3/39 | 12/302 | — | |
| **cycle 15** | 29,676,544 | **5/39 (12.82 %)** | **13/302 strict, 14/302 agnostic** | 89.74 % | **project best** |
| cycle 16 | 29,676,544 | 3/39 | 9/302 | — | |
| cycle 17 | 29,676,544 | 4/39 | 12/302 | 92.72 % | **lowest val loss of the project (1.250435)** |
| cycle 18 | 29,676,544 | 1/39 (3/39 @2,500) | 11/302 | 87.18 % | corpus v12 |
| cycle 19 | 29,676,544 | 3/39 (@1,500) | 11/302 | 90.73 % | half LR |
| cycle 20 | 29,676,544 | not evaluated | not evaluated | — | interrupted at step 2,750 |

### 2.1 Reference checkpoint

| Field | Value |
|---|---|
| Run | `phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd` |
| File | `checkpoint_best_step_00003000.pt` |
| SHA-256 | `0fa9f6fb0bf774f456596ae1a2feb170d208d4523aa69346421626a390be51e0` |
| Validation loss | 1.258183 (instruction 0.913322) |
| Frozen benchmark | 5/39 |
| Held-out | 13/302 strict · 14/302 name-agnostic |
| Syntax | 37/39 |

**This is the baseline every Phase-8 checkpoint must beat.**

### 2.2 What the Phase-7 record proves

* Lower validation loss does **not** imply better coding ability. Cycle 17
  has the project's lowest loss and a worse functional score than cycle 15.
  Cycle 12's instruction-loss-selected checkpoint was its worst.
* Scaling the model alone does not help. Cycle 13's 64.65M model reached
  0–1/39 — worse than 29.68M — because it saw 1.37 tokens per parameter
  against the 29.68M model's data volume.
* More training on the same data does not help. Cycles 10, 16, 17, 18 and 19
  each added tokens or tuned the schedule; functional results stayed flat
  or fell.
* The binding constraint was the **data**, not the hyperparameters.

---

## 3. Phase-8 results (modern architecture, multi-language corpus)

**The run that produced these checkpoints trained the correct objective.**
The first Phase-8 attempt (`phase8-multilang-132m-pretrain-v2`) was
invalidated: the trainer's targets were a copy of the input token ids, so
the model was trained to echo its input. The measured evidence is in
`docs/evaluation/loss_shift_diagnosis.json` and entry 5 of
`docs/CONTINOUS_TRAINING_LOG.md`.

**Baseline to beat: cycle 15 — 5/39 frozen, 13/302 held-out strict,
14/302 name-agnostic, syntax 37/39.**

### 3.1 First measured row — step 250 of 12,000

`phase8-multilang-132m-pretrain-v5`, checkpoint
`checkpoint_step_0000250.pt`, same decoding protocol as every other row
(greedy, BOS prepended, repetition penalty 1.1 over the full sequence,
`max_new_tokens` 140).

| Metric | Value |
|---|---|
| Parameters | 151,028,992 |
| Tokens seen | 7,639,172 (step 250 of 12,000) |
| Training loss at the checkpoint | 4.788 (from 14.84 at step 1) |
| **Frozen 39, functional** | **2 / 39** (0.0513) |
| Frozen 39, syntax (local metric) | 4 / 39 (0.1026) |
| Frozen 39, non-empty | 39 / 39 |
| Frozen 39, repeated line rate > 10 % | 8 / 39 |
| Mean generated tokens | 147.18 |
| Failure stages | parse 35 · test 2 |

**This is 2 % of the run and it is not competitive.** The Phase-7 cycle-15
model scores 5/39 with 37/39 syntactically valid, so the Phase-8 model at
step 250 is behind on every axis. The row is recorded because it is the
first *measured* Phase-8 functional result, not because it is good.

**Why it scores what it scores.** The completions echo the prompt template
(`### Instruction: ... ### Response:`) and then degenerate into repetition
("of the number of the number of ..."). 35 of the 37 failures are parse
failures of that kind. Two checks were run to make sure this is a property
of the model and not of the harness:

* **Stripping the echoed prompt does not recover valid code.** Applying
  the normalisation and re-parsing gives 2/39 syntactically valid
  completions, *fewer* than the 4/39 measured without it. The
  normalisation was therefore **not** added to the harness: it would not
  have helped, and a harness change that happens to flatter the model
  under test is not made.
* **The Phase-7 model does not echo.** 0 of the 39 cycle-15 completions
  start with the prompt template, so the difference is Phase-8-specific
  at this point in training and not an artefact of the shared protocol.

**The training signal itself was verified directly on the cached corpus.**
Decoding the first supervised target of real cached records shows it is
the first token of the *response* (the code), not of the prompt, so the
next-token alignment is right in the data as well as in the code path.
The degeneration is what an undertrained model does; the training loss
was still falling steeply (14.84 → 4.79 in 250 steps).

| Run | Parameters | Frozen 39 | Held-out 302 | Syntax | Notes |
|---|---|---|---|---|---|
| `phase8-multilang-132m-pretrain-v5` step 250 | 151,028,992 | **2/39** | — | 4/39 | 7.6M tokens seen; prompt echo plus repetition degeneration |
| *pending* | 151,028,992 | — | — | — | later checkpoints of the same run |

The Phase-8 model is evaluated on **three additional axes** that the
Phase-7 model could not be measured on, because it never produced
non-Python code and never saw a Hindi instruction:

| Suite | Contents | Execution available |
|---|---|---|
| Hindi/Hinglish suite | 246 tasks: 82 authored tasks in English, Hindi and Hinglish | Python only (195 of 246); the other 51 are reported as `execution: unavailable`, never as a zero |
| MultiPL-E `humaneval-{js,cpp,cs,go,java,rs,php}` | 161 / 161 / 158 / 154 / 158 / 156 / 161 tasks | **js and cpp** (Node 26, GCC 13); the rest are syntax-only and are reported as `execution: unavailable`, never as a zero |
| MultiPL-E `mbpp-{js,cpp}` | 2 language subsets | **js and cpp** |

The Hindi suite is **tri-lingual by construction**: the same 53 tasks
appear once per register, so the English tasks are the control for the
Hindi and Hinglish ones. The gap between the English score and the Hindi
score is what says how much following a Hindi instruction costs. The
tasks, their reference solutions and their assertions were authored
before any model was evaluated on them, and the reference solutions are
verified to pass their own assertions by
`tests/training/test_hindi_corpus.py`.

The harness is validated before it is used: `scripts/validate_multilang_harness.py`
feeds hand-written correct solutions through the exact production path and
requires them to pass. It currently passes for js and cpp in both the
canonical and the echoed-opening-brace completion shape.

### 3.1 Planned comparison set

The mission requires comparison against established open-source coding
models in a similar capability and parameter class. When the first Phase-8
checkpoint exists, the comparison will be run against models in the
1B–3B class using identical prompts and decoding settings, and recorded in
§3 above. Until those runs produce measured numbers, no claim of
comparability is made here.

---

## 4. Artefact index

| Artefact | Contents |
|---|---|
| `docs/evaluation/phase7_python_benchmark.json` | the frozen 39-task suite |
| `docs/evaluation/phase7_python_heldout_v1.jsonl` | the 302-task held-out split |
| `docs/evaluation/phase7_python_benchmark_v11_cycle15_pen1p1*.json` | cycle-15 generation output |
| `docs/evaluation/phase7_python_heldout_v1_cycle15_pen1p1.json` | cycle-15 held-out output |
| `docs/evaluation/modern_stack_benchmark.json` | Phase-8 training-stack throughput and memory measurements |
| `docs/evaluation/loss_memory_profile_132m.json` | vocabulary-projection memory and throughput measurements |
| `docs/evaluation/loss_memory_b{16,32,48,64}.json` | batch-size sweep for the launch configuration |
| `docs/evaluation/corpus_verification.json` | independent corpus composition and contamination verification |
| `docs/evaluation/phase8_*` | Phase-8 generation and evaluation outputs (pending) |
| `studio/workspace/runs/<run_id>/train_log.jsonl` | per-step training telemetry |
