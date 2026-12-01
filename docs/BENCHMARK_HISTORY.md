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

### 3.1 First measured rows — steps 1,500, 2,000, 2,500 and 3,250 of 12,000

`phase8-multilang-132m-pretrain-v5`, checkpoints
`checkpoint_step_0001500.pt`, `checkpoint_step_0002000.pt`,
`checkpoint_step_0002500.pt` and `checkpoint_step_0003250.pt`, same decoding
protocol as every other row (greedy, BOS prepended, repetition penalty 1.1
over the full sequence, `max_new_tokens` 140).

| Metric | Step 1,500 | Step 2,000 | Step 2,500 | Step 3,250 |
|---|---|---|---|---|
| Parameters | 151,028,992 | 151,028,992 | 151,028,992 | 151,028,992 |
| Tokens seen | 43,495,128 | 57,027,776 | 72,604,550 | 94,220,597 |
| Training loss at the checkpoint | 2.304 (from 14.901 at step 1) | 1.79 (from 14.901 at step 1) | 1.87 (from 14.901 at step 1) | 1.65 |
| **Frozen 39, functional** | **0 / 39** | **0 / 39** | **1 / 39** | **3 / 39** |
| Frozen 39, syntax valid | 24/39 (11 of them empty strings) | 27/39 | 30/39 | 31/39 |
| Frozen 39, non-empty | 28/39 | 39/39 | 39/39 | 39/39 |
| Frozen 39, repeated line rate > 10 % | 13/39 | 25/39 | 19/39 | 10/39 |
| Mean generated tokens | 62.00 | 87.90 | 84.08 | **49.56** |
| Failure stages | — | test 24 · parse 9 · exec 5 · timeout 1 | test 29 · parse 7 · exec 2 | test 29 · parse 5 · exec 2 |
| Identifier copied correctly (27 tasks with a reference name) | not measured | 14/27 (51.9 %) | 16/27 (59.3 %) | **11/27 (40.7 %)** |
| **Held-out 302, functional** | not measured | not measured | not measured | **6/302 strict · 8/302 name-agnostic** |
| Held-out 302, syntax valid | not measured | not measured | not measured | 141/322 (43.8 %) |

**This is not competitive, and the rows are recorded because they are the first
*valid* Phase-8 functional results.** The Phase-7 cycle-15 model scores
5/39 with 37/39 syntactically valid, so the Phase-8 model at step 3,250 is
behind on every axis.

**The direction is right, the level is not — and the step-3,250 row changes
the picture.** Between step 2,000 and step 2,500 every diagnostic moved the
correct way: functional 0 → 1, syntax 27 → 30, parse failures 9 → 7,
repetition 25 → 19, and the share of completions that define the *exact*
identifier the suite's reference solution defines rose from 14/27 to 16/27.

Between step 2,500 and step 3,250 the **functional score and the syntax rate
rose again** (1 → 3, 30 → 31) and repetition fell sharply (19 → 10) — but the
**identifier-copying rate fell** (16/27 → 11/27) and the **mean completion
length collapsed by 41 %** (84.08 → 49.56 tokens). Those two facts are
connected, and the generations show how.

**The model learned to stop early, and stopping early is now costing it the
identifier.** Three tasks, side by side, from
`docs/evaluation/phase8-v5-step{2500,3250}_benchmark_predictions.json`:

| task | prompt asks for | step 2,500 wrote | step 3,250 wrote |
|---|---|---|---|
| `py-arith-002` | `fahrenheit_to_celsius(fahrenheit)` | `def fahrenheit_to_celsius(celsius)` — **right name**, wrong body | `def celsius_to_celsius(fahrenheit)` — wrong name |
| `py-algo-001` | `binary_search(items, target)` | `def binary_search(items, target)` — **right name**, wrong body | `def find_index(items, target)` — wrong name |
| `py-basic-001` | `subtract(a, b)` | `def multiply(a, b)` — wrong name, 49 tokens | `def multiply(a, b)` — wrong name, 34 tokens |

At step 2,500 the model produced a long, repetitive answer that usually *named
the right function* and then got the body wrong. At step 3,250 it produces a
short, clean answer that names a **generic** function it has seen often —
`find_index`, `print_prime`, `count_words`, `celsius_to_celsius` — and commits
to it immediately. A longer answer leaves more opportunity to settle on the
name the prompt asked for; a 34-token answer does not.

The consequence is visible in the numbers: fewer syntax errors (7 → 5) and
much less repetition (19 → 10) because the model stops before it can repeat
itself into a broken answer, and a better functional score (1 → 3) because a
short wrong answer is still a *complete* answer that can be executed. But the
copying rate falls, and 24 of the 39 frozen tasks do not state the required
name at all — so the name has to come from the prompt, every time.

**A note on the earlier 14/27 → 16/27 reading.** That figure was re-derived
before it was extended, by searching the rule space for the rule that
reproduces both recorded values. The rule is: the denominator is the 27
frozen tasks whose reference solution defines at least one function name and
is not a dunder-only task, and a task counts when the model's completion
contains a `def <name>` whose name the reference solution also defines. It
reproduces 14/27 and 16/27 exactly, so step 3,250 is measured with the same
rule and the three numbers are comparable. Under a stricter measure - the
model's code must **parse** and define the function - the same series reads
10/27, 12/27 and 9/27.

**The held-out split, scored for the first time on any Phase-8 checkpoint.**

| suite | tasks | passed strict | passed name-agnostic |
|---|---|---|---|
| all | 302 | 6 | 8 |
| authored | 48 | 3 | 3 |
| human-eval | 164 | 3 | 3 |
| mbpp | 90 | **0** | 2 |

The MBPP block needs a caveat that the frozen suite does not: **0 of the 90
MBPP prompts state the function name their test calls.** The prompt is

```
### Instruction:
Write a python function to find minimum sum of factors of a given number.
### Input:
### Response:
```

and the test calls `find_Min_Sum`. The model cannot copy a name it was never
given, so MBPP's 0/90 strict is **under-specification, not a copying
failure**, and the name-agnostic 2/90 is the honest measure. This is the same
property the five frozen tasks have always had (`py-list-002`, `py-exc-002`,
`py-file-001`, `py-file-002`, `py-async-002`), and it caps the attainable
frozen score at about 33-34/39.

**Why the corpus was not rebuilt for this.** The mixture that produces the
dilution is measured in `docs/CONTINUOUS_TRAINING_LOG.md` entry 9: the
Phase-8 corpus is 29.7 % instruction records and 65.2 % raw code units, and
only 51.9 % of its instruction prompts present a callable signature, so about
15 % of the corpus supervises name copying, against 41.5 % in the Phase-7
corpus. That is a real 2.7x dilution. It was still **not** acted on, for two
measured reasons: the identifier rate in the Phase-8 *instruction* pool is
already higher than the Phase-7 corpus' (50.0 % vs 41.5 %), so the corpus is
not missing the signal, only diluting it; and the name-copying rate was
already climbing on its own (51.9 % → 59.3 % over 500 steps) with no corpus
change at all. Re-mixing the corpus would cost a full rebuild and a fresh
token cache - hours of CPU and a restarted run - to chase a trend that
training is already producing. The dilution is recorded here so the next
corpus version is designed with it in mind, not because it was worth
restarting the run for now.

**What the step-3,250 row changed about the plan.** The copying rate falling
while the functional score rose was not anticipated, and it moves the
diagnosis from "under-trained" to "under-trained *and* becoming terse". The
terseness is a symptom of the same thing: the model is learning the shape of
a short answer before it has learned to use the instruction to decide what
the answer is. It is not a reason to rebuild the corpus - the identifier
signal is present in the corpus - but it is a reason to watch the length
statistic alongside the copying rate, because a model that keeps getting
shorter will keep failing on the 24 tasks that require a name it has to
read out of the prompt.

**The v5 run was stopped at step 3,500 and the Hindi-capable run started.**
The reasoning is recorded in `docs/CONTINUOUS_TRAINING_LOG.md` entry 10. In
short: the v5 run cannot satisfy the Hindi requirement at all, because its
tokenizer has no Devanagari coverage and its corpus has no Hindi pool, so
every remaining GPU-hour spent on it buys a model that cannot be the
deliverable. The Phase-9 run (`phase9-multilang-132m-pretrain-v1`) is the
same architecture and the same 12,000-step schedule on corpus v2 with the v3
tokenizer, so it answers the same architectural question *and* produces the
only model that can satisfy the mission. The v5 checkpoints and every
measurement of them stay on disk as the pilot record.

### 3.1a The two recorded generation-path comparisons are invalid

`docs/evaluation/generation_path_comparison.json` records a key/value-cached
generation path measured at **0.23x and 0.29x** the speed of the uncached one -
the cache appearing to be 3.4x to 4.3x *slower*. Both comparisons are
**invalid**, and the cause was not in the generator.

The watchdog's stale-pause window was 30 minutes. A three-suite evaluation
takes longer than that, so the watchdog declared the pause over while the
measurement was still running, deleted the pause marker and put the trainer
back on the card. The step that straddled the relaunch ran at **36 tok/s**
against 16,768 tok/s normally. The comparison was measuring contention.

**The generator is genuinely slower, and the reason is the batching, not the
cache.** The cached generator groups the rows of a batch by prompt length, so
that each group needs no padding in its cache. Batched in file order the
prompts have almost all different lengths, so the groups are singletons:

| suite | cache groups | groups of size 1 | effective rows per group |
|---|---|---|---|
| frozen 39 | 37 | **35 (94.6 %)** | **1.05** |
| held-out 322 | 296 | **274 (92.6 %)** | **1.09** |

The uncached path always gets a batch of 8. The cached path was running
**8x more sequential decode steps**, each doing one eighth of the work - so
it was 8x more launch-bound and never got to save anything. A third
measurement on a quiet card, with the trainer stopped and the pause marker
fresh, confirmed the direction: the uncached path stayed at **59.0 s** while
the cached path needed **201.4 s**.

The fix that the measurement points at is a **masked padded cache** - one
cache per batch, with a key-padding mask so that rows of different lengths
can share it. That is not implemented, because an explicit attention mask
disables the FlashAttention kernel, and this project's trainer measured
**238 tok/s against 7,248 tok/s** when a mask was introduced. The
intermediate step that *is* implemented is length bucketing
(`src/evaluation/batching.py`, `--bucket-by-length`), which merges the
prompts that share a length: it lifts the effective rows per cache group
from 1.05 to 1.50 on the frozen suite and from 1.09 to 2.25 on the held-out
split. That is not enough to win, because the prompts have 26 and 138
distinct lengths respectively.

**The operational consequence: the uncached path is the default.** The two
paths produce **39/39 identical token sequences** on the real step-3,250
checkpoint, so the *scores* do not depend on which one is used - only the
speed does. `scripts/evaluate_modern.py` therefore uses the uncached
generator by default and takes `--use-cache` to opt into the cached one.

The speed comparison has **not** been re-measured under the corrected
batching; until it is, the honest statement is that the cached path is
slower on this hardware and the uncached path is used.



### 3.2 Every earlier Phase-8 score was measured on a broken harness

The numbers that preceded this section - **2/39 at step 250** and **0/39
at step 1,500** - were measured on the wrong string, and the reasoning
attached to them was wrong with them. Two separate defects sat between the
checkpoint and the scoreboard. Neither touched a weight; both are fixed,
and the invalid artefacts are kept under names that say which defect
produced them.

**Defect 1 — the scored string contained the prompt.** The Phase-7
protocol scores the *continuation*; `generate_batch` returned the whole
sequence. Every instruction-mode completion therefore began with the
prompt template, so the scored program was

```
### Instruction:
Write a Python function subtract(a, b) ...
### Response:

def subtract(a, b): ...
```

which is not Python. **35 of the 39 failures were parse failures of that
shape** - the completions looked like nonsense because the thing being
parsed was nonsense.

**Defect 2 — the batch was right padded and the logits were read at the
end.** `generate_batch` read `logits[:, -1, :]` from a right-padded
tensor, so every prompt shorter than the longest one in its batch was
continued from a context that ends in **padding** - a context the model
has never seen, because padding is masked out of the loss. It answered
with padding, which decodes to an empty string: 11 of the 39 completions
were empty. The Phase-7 evaluation generated one prompt at a time and was
never affected, so **the two models were not being compared on the same
question**.

Measured, not assumed - the same prompt alone and next to a longer one:

```
short alone      : [2, 11, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13]
short in a batch : [2, 11, 12, 13,  0,  0,  0,  0,  0,  0,  0,  0]
padding token in the batched continuation? True
```

**What the model actually does** (step 2,000, after both fixes). The first
token after a prompt is right - `P(def) = 0.95` for an instruction prompt,
`P(EOS) = 2.6e-06` - and the failures are specific:

* **repetition degeneration** (`line = line[6:]` repeated until the budget
  runs out) - the single most common failure, 25 of 39 tasks repeat a line
  more than 10 % of the time;
* **the wrong function** (`def is_prime` and `def print_primes` for a
  fizzbuzz task, `def factorial` for a factorial task): the instruction was
  not followed at all;
* **the wrong identifier** (`NameError: name 'subtract' is not defined`):
  the body was right and the name was not - 6 of the 39 tasks.

Both of the first two are what an undertrained model does, and both improve
with training: step 2,000 is 17 % of the run and the training loss is still
falling.

**A corpus hypothesis that was measured and dismissed.** The corpus states
the identifier its own solution defines in only half of the Python
instruction records, which looks like the reason the model invents names.
The same statistic on the Phase-7 corpus - the one that produced the 5/39
model - is **lower**:

| Corpus | Prompt states the identifier |
|---|---|
| `nyxo-code-python-corpus-v11` (Phase-7, 5/39) | **41.5 %** |
| `nyxo-code-python-corpus-v12` (Phase-7) | 41.5 % |
| `nyxo-code-multilang-corpus-v1` (Phase-8) | **50.0 %** |

The identifier gap is therefore **not** what separates the two models, and
the corpus was **not** rebuilt for it. The measurement is the reason: without
it, a run would have been restarted on the strength of a hypothesis the
comparison refutes.

| Run | Parameters | Frozen 39 | Held-out 302 | Syntax | Notes |
|---|---|---|---|---|---|
| `phase8-multilang-132m-pretrain-v5` step 250 | 151,028,992 | *(void)* | — | — | prompt included in the scored string |
| `phase8-multilang-132m-pretrain-v5` step 1,500 | 151,028,992 | 0/39 | — | 24/39 | padding in the generation context |
| `phase8-multilang-132m-pretrain-v5` step 2,000 | 151,028,992 | **0/39** | — | 27/39 | 17 % of the run; degeneration dominates |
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

### 3.4 The Hindi branch is parked — the deliverable is the English-only run

**On 2026-12-01 at about 19:40 local the owner changed the objective:** drop
the Hindi and Hinglish requirement, and train an **English + coding**
specialist. No multilingual instruction understanding is claimed, and none is
measured, from this point on.

That decision reverses the v5 → v3 switch recorded in entry 11 of
`docs/CONTINUOUS_TRAINING_LOG.md`, and it does so on the evidence:

| | v3 branch (`phase9-multilang-132m-pretrain-v1`) | v5 branch (`phase8-multilang-132m-pretrain-v5`) |
|---|---|---|
| Corpus | v2 — 692,192 records, 160.2 M → 180.6 M tokens, **11.46 % of them Hindi** | v1 — 638,778 records, 160,235,224 tokens, **no Hindi pool** |
| Tokenizer | `phase9_byte_level_bpe_32k_v3` (Devanagari at 1.6162 chars/token) | `phase8_byte_level_bpe_32k_v1` |
| Why it existed | the Hindi requirement | the English + code deliverable |
| Step reached | 1,000 of 12,000 | **3,500 of 12,000** |
| Best functional score | see below | **3/39 frozen at step 3,250** — the best valid Phase-8 result |
| Resumable checkpoint on disk | `checkpoint_step_0001000.pt` | `checkpoint_step_0003500.pt` + optimiser state |

**v5 is resumed, not restarted.** It is the English-only configuration, it was
3,500 steps further along, and it already carries the best measured functional
result in the project, so continuing it costs nothing and restarting costs
about 1.8 GPU-hours. It was resumed at 14:13:41Z on 2026-12-01 from
`checkpoint_step_0003500.pt` with the optimiser state restored
(`optimizer_restored: true`), at ~15,500 tok/s and 97 % GPU utilisation.

**Nothing is deleted.** The v3 branch stays on disk in full - its corpus, its
tokenizer, its token cache, its checkpoints and its partial evaluation output
- labelled as the parked branch rather than the deliverable. The Hindi
evaluation suite (`docs/evaluation/hindi_benchmark.json`, 246 tasks), its
sandbox test plan (`scripts/hindi_sandbox_tests.py`) and the authored
Hindi corpus (`src/training/data/hindi_corpus.py`) also stay: they are the
record of a branch that was measured and then set aside, and the register
instrument built for them (`scripts/analyse_hindi_registers.py`) is kept and
tested.

**What the parked branch had measured.** Its step-1,000 checkpoint was scored
on the frozen 39-task suite before the branch was stopped
(`docs/evaluation/phase9-v3-step1000_functional.json`):

| Metric | v3 branch, step 1,000 | v5 branch, step 3,250 |
|---|---|---|
| Frozen 39, functional | **2 / 39** | 3 / 39 |
| Frozen 39, failure stages | parse 15 · test 19 · exec 3 | test 29 · parse 5 · exec 2 |
| Frozen 39, syntax valid | 24/39 | 31/39 |
| Frozen 39, non-empty | 39/39 | 39/39 |
| Frozen 39, repeated line > 10 % | 19/39 | 10/39 |
| Mean generated tokens | 89.28 | 49.56 |
| Distinct first lines | 36 / 39 | — |
| Immediate EOS | 0 / 39 | — |

**These two rows are not a like-for-like comparison** - step 1,000 against
step 3,250 - and no claim is made that one corpus is better than the other. The
v5 branch at step 1,000 was never scored, so the honest comparison is not
available; and a 39-task functional score is too small a sample to carry the
weight of a corpus decision on its own.

One observation is recorded because it is a real measurement and not a
conclusion: the parked branch reached 2/39 at step 1,000 while the v5 branch
was still at 0/39 at step 2,000. Corpus v2 differs from corpus v1 by the
Hindi pool **and** by a near-duplicate and contamination re-screening that v1
did not get. Which of the two produced the difference is not established here.
It is worth one line in the scaling plan rather than a restart of the pilot:
the 2-3B run should use the **re-screened** corpus with the Hindi pool
removed, not corpus v1. The pilot is resumed on v5 because it is 3,500 steps
further along, it already holds the best measured result, and restarting the
pilot is not a decision a 39-task score can justify.

The held-out suite of the parked branch was **not** completed (about 20 of 302
tasks) and no held-out number is claimed for it; the partial file is kept as it
stands.

### 3.5 Planned comparison set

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
| `docs/evaluation/phase8-v5-step2000*` | **valid** Phase-8 generation and functional results (step 2,000) |
| `docs/evaluation/phase8-v5-step2500*` | **valid** Phase-8 generation and functional results (step 2,500) |
| `docs/evaluation/phase8-v5-step3250*` | **valid** Phase-8 generation and functional results (step 3,250), including the first held-out score on any Phase-8 checkpoint |
| `docs/evaluation/generation_path_comparison.json` | **invalid**: both comparisons ran with the trainer back on the card (see §3.1a) |
| `docs/evaluation/phase9-v3-step1000_*` | the **parked** Hindi branch: frozen-suite generation and functional result at step 1,000 (2/39) — see §3.4 |
| `docs/evaluation/tokenizer_v1_vs_v3.json` | the measured v1 vs v3 tokenizer comparison |
| `docs/evaluation/phase8-v5-step1500-PROMPT-INCLUSION-*` | void: the scored string contained the prompt |
| `docs/evaluation/phase8-v5-step1500-PADDED-BATCH-*` | void: the generation context ended in padding |
| `docs/evaluation/phase8-v5-step250-PROMPT-INCLUSION-*` | void: the scored string contained the prompt |
| `docs/evaluation/heldout_reference_functional.json` | the held-out scorer validated on the reference solutions (302/302) |
| `docs/evaluation/loss_shift_diagnosis.json` | the copy-vs-next-token objective measurement |
| `studio/workspace/runs/<run_id>/train_log.jsonl` | per-step training telemetry |
