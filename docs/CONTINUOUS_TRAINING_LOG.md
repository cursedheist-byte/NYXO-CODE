# NYXO-CODE — Continuous Training Log

**Purpose:** a persistent, chronological record of the development cycle:
train → checkpoint → evaluate → benchmark → identify weakness → improve →
continue. Every number in this file is measured, not estimated.

**Rules for this log**
* Every entry states the measurement that produced it and the file that
  records it.
* Nothing is reported as complete without evidence on disk.
* A regression is recorded as loudly as an improvement.

---

## Entry 0 — 2026-11-16 → 2026-11-17 · Phase 1 audit and platform rebuild

### MODEL STATUS

| Field | Value |
|---|---|
| Architecture at entry | decoder-only, 8L/8H/d512/FFN2048, LayerNorm, learned absolute positions, GELU, manual attention, ctx 512, tied embeddings |
| Parameters | **29,676,544** (rebuilt and counted in the project venv; matches the cycle-19 report) |
| Tokenizer | `phase7-8k-v1`, byte-level BPE, vocab 8,192, identity normalisation |
| Current checkpoint | `phase7-python-cycle20-29m-sft-b-…/checkpoint_step_00002750.pt` (latest) |
| Best checkpoint | `phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd/checkpoint_best_step_00003000.pt`, SHA-256 `0fa9f6fb…be51e0` |
| Lifetime tokens processed | ≈ 610,214,869 across all documented runs |

### TRAINING STATUS

| Field | Value |
|---|---|
| Stage at entry | SFT, cycle 20, step 2,750 of 3,000 |
| Epoch / step | 2,750 / 3,000 (stage B of cycle 20) |
| Training loss | 0.7661 (step 2,720) |
| Validation loss | 1.264254 (step 2,500) |
| Learning rate | 5.26e-05 (linear decay, warmup 150) |
| GPU utilisation | 0 % — **no training process was running** |
| VRAM usage | 1,115 MiB / 12,227 MiB (desktop apps only) |
| RAM usage | 24 GiB total, ~11 GiB in use |

**Cycle 20 did not complete.** The trainer (pid 19132) and its watchdog both
died at 23:38 on 2026-11-16; the log's last line is the step-2,750
checkpoint. Cycle 20 was never evaluated.

### BENCHMARK STATUS

| Checkpoint | Frozen 39-task | Held-out 302 | Syntax |
|---|---|---|---|
| **Cycle 15 (best)** | **5/39 (12.82 %)** | **13/302 (4.30 %)** | 94.87 % |
| Cycle 17 | 4/39 | 12/302 | 92.72 % |
| Cycle 18 | 1/39 (3/39 @2,500) | 11/302 | 87.18 % |
| Cycle 19 | 3/39 (@1,500) | 11/302 | 92.31 % |
| Cycle 20 | not evaluated | not evaluated | — |

**Regressions and plateaus:** cycles 16–19 all lowered loss or raised syntax
while functional results stayed flat or fell. Cycle 13's 64.65M model reached
0–1/39, worse than the 29.7M model. No checkpoint has ever been promoted.

### STORAGE STATUS

| Field | Value |
|---|---|
| Remaining disk (at audit start) | **5.57 GiB** — below the trainer's own 5 GB floor |
| Checkpoint storage | 28,441 MB across 79 `.pt` files |
| Dataset storage | 7,126 MB (12 corpus versions) |
| Repository storage | 7,501 MB (66 clones) |
| Space recovered this pass | **12.67 GiB** (37 files, `scripts/cleanup_storage.py`) |
| Remaining disk (after cleanup) | **18.24 GiB** |

### NEXT ACTION

Identified weaknesses, in priority order: (1) the corpus is 99.8 % Python
and provides only 0.96 tokens per parameter; (2) the fp32 trainer caps the
model at ~64M parameters; (3) the architecture cannot exceed ctx 512;
(4) validation loss is an invalid selection metric.

Planned milestone: rebuild the architecture and the training stack, rebuild
the corpus multi-language, then pretrain at the largest size this hardware
supports and evaluate against cycle 15 on the identical frozen suites.

---

## Entry 1 — 2026-11-17 · Modern architecture and training stack

### MODEL STATUS

| Field | Value |
|---|---|
| New architecture | `src/model/modern/` — RoPE, RMSNorm, SwiGLU, GQA, QK-norm, fused SDPA attention |
| Parameters (132M target) | 132,154,624 |
| Parameters (274M target) | 274,255,872 |
| Context | 1,024 (2,048 supported and measured) |
| Tokenizer | `phase7-8k-v1` unchanged — the new architecture resolves its vocabulary from the artifact exactly as the old one did |
| Current checkpoint | none yet — the Phase-8 model has not been trained |

### TRAINING STATUS

Measured on the RTX 5070 (bf16 autocast, gradient checkpointing on, fused
AdamW, 16,384 tokens per micro-step). Source:
`docs/evaluation/modern_stack_benchmark.json`.

| Configuration | Parameters | tokens/s | s/step | Peak allocated | Peak reserved |
|---|---|---|---|---|---|
| Modern 29M equivalent | 29,894,144 | **51,000** | 0.321 | 2,502 MB | 3,052 MB |
| Modern 48M | 48,265,600 | 34,279 | 0.478 | 2,886 MB | 3,348 MB |
| Modern 132M (GQA) | 132,154,624 | **16,909** | 0.969 | 4,434 MB | 5,108 MB |
| Modern 148M (MHA) | 147,883,264 | 15,263 | 1.073 | 4,610 MB | 5,598 MB |
| Modern 274M (GQA) | 274,255,872 | **9,822** | 1.668 | 6,684 MB | 8,068 MB |
| Modern 274M (GQA), ctx 2,048 | 274,255,872 | 8,981 | 1.824 | 6,696 MB | 8,080 MB |

**Throughput versus the Phase-7 stack at the same model size: 51,000 vs
~10,800 tokens/s — a 4.7× improvement**, with less than half the reserved
VRAM. A 274M-parameter model trains on this 12 GB card.

### BENCHMARK STATUS

No new checkpoint yet, so no new benchmark numbers. The comparison baseline
is fixed and unchanged: **cycle 15, 5/39 frozen, 13/302 held-out**.

### STORAGE STATUS

| Field | Value |
|---|---|
| Remaining disk | 13.6 GiB |
| Checkpoint format | bf16 weights + a separate optimiser file (132M → 0.25 GB + 0.79 GB) |
| Space recovered this pass | 0 |

### NEXT ACTION

Build the multi-language corpus and the Phase-8 tokenizer, then pretrain the
132M model on it. Weakness targeted: token starvation and single-language
data. Expected milestone: a first Phase-8 checkpoint with a measured
functional score on the frozen suites.

---

## Entry 2 — 2026-11-17 · Multi-language corpus v1

### MODEL STATUS

| Field | Value |
|---|---|
| Architecture | unchanged from Entry 1 |
| Parameters | unchanged (132M target) |
| Current checkpoint | none yet |

### TRAINING STATUS

Not started — the corpus and tokenizer are the blockers.

### BENCHMARK STATUS

Not started.

### STORAGE STATUS

| Field | Value |
|---|---|
| New corpus | `nyxo-code-multilang-corpus-v1` — train 1.57 GB, validation 37.4 MB, dev 14.4 MB |
| Records | **549,370** (from 625,259 candidates) |
| Languages | **35**, covering all 15 priority languages |
| Non-Python share | **69.0 %** (Phase-7 corpus: 0.2 %) |
| Removed | 71,402 exact duplicates · 20 contamination hits · 4,180 near duplicates |
| Extracted | 231,128 instruction records + 394,131 tree-sitter code units from 66 repositories |

### NEXT ACTION

Train the Phase-8 tokenizer (`phase8-32k-v1`, vocab 32,768) on a
language-balanced sample including a Devanagari slice, then tokenise the
corpus and launch the 132M pretraining run.

Weakness targeted: the model's single-language blindness and token
starvation.

Expected milestone: a 132M checkpoint trained on ≥ 100M tokens of
multi-language data, evaluated on the frozen suites.

---

## Entry 3 — 2026-11-17 · Phase-8 tokenizer

### MODEL STATUS

| Field | Value |
|---|---|
| Tokenizer | `phase8-32k-v1` — byte-level BPE, vocab 32,768 |
| Training input | 98,614 language-balanced samples / 136,020,404 characters |
| Devanagari samples | 2 — **the available corpora contain no Hindi data at all** |
| Backward compatibility | `phase7-8k-v1` retained and untouched; the new architecture resolves the vocabulary from whichever artifact is configured |

### NEXT ACTION

Tokenise the multi-language corpus, then launch the 132M pretraining run.

---

## Entry 4 — 2026-11-19 · Harness repair, corpus rebuild, loss-memory fix

### MODEL STATUS

| Field | Value |
|---|---|
| Architecture | unchanged from Entry 1 |
| Parameters (132M config, 32k vocab) | **151,028,992** (132M config + 32,768-token embedding) |
| Tokenizer | `phase8-32k-v1`, unchanged |
| Current checkpoint | none yet — still no Phase-8 model has been trained |

### TRAINING STATUS

Not started. The launch configuration was settled by measurement instead of
estimate (`docs/evaluation/loss_memory_profile_132m.json`,
`docs/evaluation/loss_memory_b*.json`).

**The vocabulary projection was the memory bottleneck, and chunking alone did
not fix it.** With a 32k vocabulary the logit tensor for a 32 × 1,024 batch is
2.1 GB in bf16 plus a 4.3 GB float32 copy. Measured on the RTX 5070, bf16
autocast, gradient checkpointing on, 32 × 1,024 tokens, 75 % supervised:

| Loss variant | Peak allocated | Peak reserved | tokens/s |
|---|---|---|---|
| unchunked | 15,099 MB | **18,202 MB** | 7,541 |
| chunk 4,096, logits retained | 7,931 MB | 9,242 MB | 19,020 |
| **chunk 4,096, logits recomputed** | **4,545 MB** | **5,658 MB** | 17,239 |
| chunk 1,024, logits recomputed | 4,479 MB | 5,370 MB | 17,810 |

All four variants produced the **same loss (0.011879)**, so the memory
optimisation is numerically neutral.

Two findings worth recording:

* The unchunked path reserved **18.2 GB on a 12.2 GB card**. It did not fit;
  the driver spilled to system memory, which is why it was also the slowest
  variant despite doing the least work.
* `cross_entropy` retains its float32 log-softmax output for the backward
  pass, so a plain chunk loop keeps one retained copy per chunk and the peak
  is **not** bounded by the chunk size. The fix is to *recompute* the chunk
  logits during the backward pass, so only one chunk exists at a time. That
  is what `loss_chunk_recompute` does, and it is now the default.

Batch sweep at chunk 4,096 with recomputation (75 % supervised):

| Batch | Total tokens | Peak reserved | tokens/s |
|---|---|---|---|
| 16 | 16,384 | 4,044 MB | 14,010 |
| **32** | **32,768** | **5,658 MB** | **14,390** |
| 48 | 49,152 | 8,204 MB | 12,509 |
| 64 | 65,536 | 9,948 MB | 13,267 |

**Launch configuration selected: `--max-tokens-per-batch 32768
--max-records-per-batch 128`.** Throughput peaks at batch 32 and the
remaining headroom (12,227 MiB card, 5,658 MB reserved) is enough for the
optimiser state.

### BENCHMARK STATUS

No Phase-8 checkpoint exists yet, so there are no new functional scores. The
baseline to beat remains **cycle 15: 5/39 frozen, 13/302 held-out**.

### CORPUS STATUS

The corpus was rebuilt twice, and the second rebuild was triggered by a
finding in the first.

**Rebuild 1 — corrected MBPP policy.** The builder had protected *all* 974
MBPP problems, which discarded legitimate training data including the
execution-verified task pairs. The policy now protects only the MBPP range
the held-out suite actually uses (task ids 511–600, verified against the
held-out suite's own `source_id` values). Contamination drops fell from 1,085
to 292.

**Rebuild 2 — the screening itself was broken.** The builder's own report
was not accepted as evidence. `scripts/verify_corpus_contamination.py`
re-derives the answer from the written files with an independent
implementation, and it disagreed with the builder on every borderline
record. Chasing that disagreement found **four defects** in the screen,
all of which let near-duplicates of the evaluation tasks into the corpus
while the builder reported it clean:

1. **The MBPP range was over-protected.** The builder screened against
   *all* 974 MBPP problems, discarding legitimate training data including
   the execution-verified task pairs. The policy now protects only the
   range the held-out suite uses (task ids 511–600, verified against the
   suite's own `source_id` values).
2. **The overlap was measured against a union, not per task.** Every
   HumanEval prompt shared one label, so a record closely matching *one*
   of them had its overlap counted against all 164. A measured example: a
   record covering 87 of 248 shingles of HumanEval/123 (0.35) scored only
   0.32 once diluted across the family — and survived. Every protected
   item now carries its own label.
3. **The denominator was the candidate, not the protected item.**
   `overlap / len(candidate_shingles)` cannot answer "does this record
   reproduce a benchmark task", because a long record has many more
   shingles than the task. The screen now measures the **coverage** of
   the protected item alongside the Jaccard, and drops a record if either
   reaches the threshold. A minimum of 6 matching phrases stops a short
   benchmark prompt from being "covered" by coincidental common words.
4. **The frozen benchmark was never screened against at all**, and the
   held-out suite's reference solutions were never indexed (the field is
   called `solution`, not `canonical_solution`). The screen now covers 615
   protected items — 39 benchmark + 164 HumanEval + 90 MBPP + 322
   held-out — against 294 before.

**The threshold is measured, not chosen by feel.**
`scripts/measure_contamination_distribution.py` scans the corpus and
reports the whole distribution
(`docs/evaluation/contamination_distribution.json`):

| Threshold | Records removed | Share of corpus |
|---|---|---|
| 0.20 | 1,212 | 0.18 % |
| 0.25 | 560 | 0.084 % |
| **0.30 (adopted)** | **330** | **0.050 %** |
| 0.35 | 180 | 0.027 % |
| 0.50 | 36 | 0.005 % |

The records the screen catches are the carried-forward Phase-7 Python
backbone entries that reproduce held-out MBPP problems and the project's
**own frozen benchmark tasks** (`mbpp:530`, `benchmark:py-std-001`,
`benchmark:py-algo-002`, coverage 0.57–0.68). Removing half a percent of
the corpus costs effectively no training data and removes every
near-benchmark record.

The screening implementation now lives in one place,
`src/training/data/contamination.py`, imported by both the builder and the
verifier, so the two can no longer disagree about the algorithm. A test
asserts that the builder's threshold is the shared one — a local copy of
the constant once shadowed the shared value and silently made the corpus
and the verifier disagree.

Corpus composition, read back from the written files rather than from the
builder's statistics:

| Field | Value |
|---|---|
| Records | **664,061** (train 638,908 · validation 19,182 · dev 5,971) |
| Languages | **37** — all 15 priority languages present |
| Python share | **42.9 %** (Phase-7 corpus: 99.8 %) |
| Non-Python share | **57.1 %** |
| Leading languages | typescript 123,936 · rust 107,422 · javascript 43,408 · go 40,935 · java 10,173 · cpp 8,243 · sql 7,711 · bash 6,761 · php 5,645 · csharp 5,554 · c 5,154 |
| Sources | repositories 361,653 · Python backbone 114,818 · CodeFeedback 112,605 · Magicoder 74,985 |
| Removed | 154,448 exact duplicates · contamination hits at threshold 0.30 · near duplicates |

> The final counts above are the ones the rebuilt corpus will carry; the
> verification file is the authority and is regenerated with the corpus.

### HARNESS STATUS

The MultiPL-E execution harness had a confirmed bug and was repaired, then
repaired again after the first repair was shown to be incomplete.

* **Root cause.** MultiPL-E prompts end with an *open* function signature and
  the test block is appended verbatim, but the two families of languages
  differ: cpp, cs, java and rs append a test block that **starts** with the
  closing brace, while js, go and php append one that does not, so the
  completion has to close the function itself. The original harness assumed
  the first convention for every language, which made every JavaScript
  candidate fail with `SyntaxError: Unexpected end of input`.
* **First repair** (a brace-balance heuristic) passed JavaScript but broke
  C++, because a net brace count cannot distinguish "the body closes itself"
  from "the body closes the duplicated opening brace". The heuristic was
  replaced with a candidate-assembly search: a small set of assemblies is
  generated and the first one that is brace-balanced **and parses** is
  selected. That requires no assumption about which brace belongs where.
* **Validation.** `scripts/validate_multilang_harness.py` now feeds
  hand-written correct solutions through the exact production path, in both
  the canonical and the echoed-opening-brace shape, for both executable
  languages. All four cases pass (`stage=run`, `passed=True`). Ten
  regression tests in `tests/evaluation/test_multilingual_assembly.py` pin
  the behaviour down.

The whole test suite now runs from any working directory (a root
`conftest.py` puts the project root on `sys.path`, and two tokenizer tests
that used a working-directory-relative fixture path were made
root-relative): **153 tests pass**.

### STORAGE STATUS

| Field | Value |
|---|---|
| Remaining disk | 4.82 GiB |
| Largest consumers | training runs 15.2 GB · datasets 9.0 GB · repository clones 7.3 GB |
| Checkpoint pruning | the trainer now keeps the last 2 intermediate checkpoints; the promoted checkpoint, the loss-tracked checkpoint and the final checkpoint are never pruned |
| Disk floor | `cleanup_storage.py --dry-run` reports 0 files removable — everything left in `runs/` is protected by its hard-protected list |

### NEXT ACTION

Rebuild the token cache against the rebuilt corpus, then launch the 132M
pretraining run with the measured configuration
(`--max-tokens-per-batch 32768 --max-records-per-batch 128`).

Weakness targeted: the trainer could not fit its own logit tensor on the
card, which capped the usable batch size and therefore the tokens per
parameter.

Expected milestone: a 132M checkpoint trained on the multi-language corpus,
evaluated on the identical frozen suites as cycle 15.

### OPEN GAPS (unchanged)

* **No Hindi or Hinglish data exists.** The corpus contains **1** Devanagari
  record out of 664,279. The available instruction datasets are entirely
  English. This cannot be solved by tuning and needs an authored or
  acquired Hindi corpus.
* **Only js and cpp can be executed.** The WSL2 sandbox has Node 26 and
  GCC 13 but no Rust, Go, JDK, .NET or PHP, and `sudo` needs a password, so
  cs, go, java, rs and php are reported syntax-only and are never given a
  pass rate of zero.

## Entry 5 — 2026-11-22 · The training objective was wrong

**This is the most important entry in this log.** The Phase-8 run that was
launched on 2026-11-22 was stopped after ~215 steps because the model was
not being trained to predict the next token. It was being trained to
predict the token it had just been given.

### WHAT WAS WRONG

`src/training/modern/data.py::_build_targets` returned the input token ids
unchanged:

```python
targets = record_ids        # position t predicts the token at t
```

The model was therefore asked to predict `input_ids[t]` from the hidden
state at position `t` — the token it had just been given. Nothing about
the objective said "predict what comes next".

### WHY IT LOOKED HEALTHY

This is what made the bug survive a dry run, a benchmark sweep and a
six-hour launch. The modern configuration ties the LM head to the token
embedding (`tie_embeddings: true`) and scales the embedding by
`sqrt(embedding_dim)` (`scale_embeddings: true`). The logit of the *input*
token is therefore

    ||emb(x)||^2 * embedding_dim  ~=  0.307 * 768  ~=  236

at initialisation. A logit of 236 against a 32,768-way vocabulary means a
probability of essentially 1 for the input token, so the copy task was
already solved before the first optimiser step. The loss then fell
smoothly and looked like a model that was learning:

| step | train_loss (broken) | expected for a real LM |
|---|---|---|
| 1 | 0.071 | ~14 (random init) |
| 99 | 0.002077 | ~8-10 |
| 114 | 0.001509 | — |
| 212 | 0.000175 | ~6-7 |

The Phase-7 stack was **not** affected: `src/model/training.py` builds
`input_ids = padded[:, :-1]` and `targets = padded[:, 1:]`. The missing
shift was a regression introduced with the modern stack, so it was never
caught by the Phase-7 pipeline.

Worse, the test suite *enforced* the bug.
`tests/training/test_modern_data.py::test_collate_pads_and_masks_targets`
asserted `targets[1, 0] == BOS` — the signature of the copy convention —
and passed. It has been rewritten.

### HOW IT WAS FOUND AND MEASURED

`scripts/diagnose_loss_shift.py` trains the same small model twice on the
real corpus, once with each convention, and writes
`docs/evaluation/loss_shift_diagnosis.json`:

| convention | initial loss | final loss (200 steps) |
|---|---|---|
| legacy copy | 5.366 | 0.504 |
| **next token (fixed)** | **10.438** | **5.979** |

`ln(32768) = 10.397`. The fixed objective starts at **10.438**, which is
the uniform-prediction loss of a model that knows nothing about the
corpus — the only defensible starting point, and within 0.4 % of the
theoretical value. The copy objective starts 48 % *below* uniform, which
is the arithmetic signature of the task having been solved in advance.

### THE FIX

* `_build_targets` now produces next-token targets
  (`targets[:, :-1] = ids[:, 1:]`), and the prompt mask follows the shift:
  the token predicted at position `t` is `ids[t+1]`, so it belongs to the
  prompt when `t + 1 < prompt_length`. The first response token is
  predicted from the last prompt token, which is what the instruction
  format intends.
* `scripts/profile_loss_memory.py` synthesised `targets = input_ids.clone()`
  and has the same bug; it now synthesises shifted targets. The memory
  numbers it measures are unaffected, but the loss it reported (0.011879)
  was measured in the broken regime and has been re-measured.
* `tests/training/test_loss_shift.py` (10 tests) pins the convention down
  at both levels: the shape of the target array, and the observable
  consequence that a freshly initialised model must report about
  `ln(vocab_size)`.

After the fix, the 132M dry run reports **train_loss 14.007** instead of
0.011879, at 18,010 tok/s.

### TWO MORE BUGS FOUND WHILE FIXING THIS ONE

Both were found by the new tests, and both would have cost the run.

1. **A skip bug in the resume cursor.** The cursor that decides how many
   batches of an epoch were already trained on was compared against the
   *live* `self.batch_cursor`, which grows as the epoch is consumed. The
   effect was that the trainer skipped **every other batch** — half the
   data. The cursor is now captured once when the epoch starts. Regression
   test: `test_a_fresh_run_processes_every_batch_it_pulls`.

2. **A torn checkpoint could take the whole run with it.** `torch.save`
   wrote in place, so a reboot during a write left a truncated file. The
   supervisor selected the resume point by *file existence*, so it would
   have picked the truncated file, failed to load it, and looped. Now:
   checkpoints are written to a temporary file and renamed into place
   (`os.replace`, atomic within a filesystem); the supervisor *loads* each
   candidate and falls back to an older one; a missing optimiser file is
   survivable (the weights and the step counter are restored and the Adam
   moments start from zero); and **two** checkpoints keep their optimiser
   state instead of one, so a torn newest file still leaves a complete
   resume point behind it.

A third defect was fixed at the same time: every epoch replayed the
identical batch order, because a fresh batcher was created with the same
seed each time. The batch order now depends on the epoch index, and the
epoch index and batch cursor are part of the checkpoint, so a resumed run
continues in the data stream instead of replaying it.

### TRAINING STATUS

| Field | Value |
|---|---|
| Phase-8 run | **stopped at step ~215 of 12,000** and invalidated — see `studio/workspace/runs/phase8-multilang-132m-pretrain-v2/INVALIDATED.md` |
| Parameters | 151,028,992 |
| Dry run after the fix | train_loss 14.007 · 18,010 tok/s · 1.654 s/step · peak 5,641 MB |
| Test suite | **192 passed** (was 170) |
| Checkpoints evaluated | **none** — the 5/39 bar from cycle 15 is still unbeaten and still unchallenged |

### BENCHMARK STATUS

Unchanged. The frozen 39-task suite still reports the Phase-7 cycle-15
result of 5/39 (13/302 on the held-out suite). **No Phase-8 checkpoint has
been functionally evaluated**, because no valid Phase-8 checkpoint exists
yet.

### STORAGE STATUS

| Field | Value |
|---|---|
| Free disk | 19.52 GiB |
| Stopped run | kept in full as evidence; the 336 MB checkpoint and the loss curve are not deleted |
| Checkpoint policy | the two newest step checkpoints keep their optimiser state; older ones are demoted to weights-only |

### NEXT ACTION

Relaunch the 132M run with the corrected objective, then evaluate the
first checkpoints on the frozen suites.

Weakness targeted: the run that was stopped was not a language model at
all.

Expected milestone: a 132M checkpoint trained on the multi-language corpus
with a real language-modelling objective, evaluated on the identical
frozen suites as cycle 15.

## Entry 6 — 2026-11-23 · The lock file was killing the run, and the machine keeps rebooting

### WHAT HAPPENED

Entry 5 fixed the training objective. The run was relaunched and trained
correctly - **loss 14.4 → 7.2 in 84 steps** - and then died after five
minutes with `returncode 1073807364` (`DBG_TERMINATE_PROCESS`), the same
code as the first attempt. The supervisor logged `restarting_in` and then
nothing: it died in the ten-second sleep before it could restart the
trainer.

Two causes, both found by instrumenting the process tree.

### CAUSE 1: THE MACHINE REBOOTS

`LastBootUpTime` shows the machine booted at **22:22:49** on 2026-11-22,
and the trainer was terminated at **16:13:16** - before that boot. So the
run was killed by an *earlier* reboot, and the machine rebooted again six
hours later. The pattern across the programme is now: reboots every few
hours, no warning, and they kill the trainer, the supervisor, and anything
else that is running.

**Consequence.** A 5.5-hour run cannot be assumed to survive. The cost of
a reboot is the work since the last checkpoint, which is why the
checkpoint interval was tightened from 500 steps to **250** (about seven
minutes) for the run that is live now.

### CAUSE 2: THE LOCK FILE KILLED THE SUPERVISOR IT WAS CHECKING

The supervisor's lock file recorded its pid, and a second supervisor
decided whether the first was still alive with the usual Unix idiom:

```python
pid = int(lock_path.read_text().strip())
os.kill(pid, 0)          # "is this process alive?"
```

**On Windows `os.kill` is not a probe.** Python implements it with
`TerminateProcess` for every signal except the two console control
events, so `os.kill(pid, 0)` *terminates* the process it is checking.
The first supervisor was killed by its own lock check. Its trainer was
orphaned and kept running, the second supervisor started a second
trainer, and **two trainers wrote into the same run directory**:

| symptom | value |
|---|---|
| duplicate step numbers in `train_log.jsonl` | 2 |
| trainer processes | 2 |
| GPU memory | 11,757 MB of 12,227 MB |

Two trainers writing the same run directory corrupt it: duplicate steps in
the log, two writers racing over the checkpoints, and twice the memory on
the card.

### THE FIX

* `src/training/modern/lock.py` provides `process_is_alive`, a liveness
  probe that uses the Win32 process handle and **never** signals the
  process it inspects, and `RunLock`, a self-healing lock file whose owner
  is checked with that probe.
* The supervisor uses `RunLock` for its own lock.
* **The trainer now takes its own lock on the run directory**
  (`<run_dir>/trainer.lock`). One trainer per run directory is now
  enforced regardless of how the trainer was started, which is the
  invariant that actually matters.
* `tests/training/test_lock.py` (8 tests) pins the properties down,
  including the one that matters most: *the probe must not kill the
  process it inspects*.

Verified end to end against the live run: a launcher fired at a running
supervisor was **refused** - one `starting` event in the supervisor log,
the process tree unchanged at four processes, zero duplicate steps, and
the running supervisor still alive.

### TRAINING STATUS

| Field | Value |
|---|---|
| Live run | `phase8-multilang-132m-pretrain-v5` (the v3 and v4 directories are kept as evidence) |
| Loss at step 162 | **5.44**, from 14.84 at step 1 |
| Throughput | 19,388 tok/s, 1.667 s/step |
| ETA | 5.5 hours for 12,000 steps |
| Parameters | 151,028,992 |
| Checkpoint interval | 250 steps (about 7 minutes of work at risk per reboot) |
| Test suite | **517 passed**, 7 skipped |

### AUTO-RESUME

`scripts/install_autoresume_task.ps1` now has two modes:

* `-Mode Startup` (default) writes a launcher into the current user's
  Windows Startup folder. **No elevation needed.** It starts the
  supervisor at sign-in, and the supervisor resumes from the newest
  checkpoint that can be loaded.
* `-Mode Scheduled` registers a SYSTEM at-startup scheduled task. It
  survives a reboot with no sign-in, but it needs an elevated PowerShell.

Both are dry-run by default; `-Install` makes the change and `-Uninstall`
reverses it. **The Startup-folder launcher has not been installed** -
that is a persistent registration outside the project directory, and it is
waiting for an explicit decision. The mechanism itself is validated: the
exact launcher content is kept at `studio/workspace/tmp/launcher_test.cmd`
and was fired against the live run to confirm the lock refuses it.

### THE HINDI AND HINGLISH CORPUS

The corpus contained **one** Devanagari record out of 663,949. The
authored bank in `src/training/data/hindi_corpus.py` closes that gap:

| Field | Value |
|---|---|
| Authored tasks | **82** |
| Instructions per task | 5 (1 English, 2 Hindi, 2 Hinglish) |
| Total instructions | **246** |
| Languages | **all 15 mission languages**: Python 65 · TypeScript 2 · JavaScript 2 · SQL 2 · Java · Bash · C++ · Go · Rust · C# · C · PHP · PowerShell · HTML · CSS (1 each) |
| Topics | 38 |
| Training records | 246 |
| Evaluation tasks | **246** (82 per register) |
| Executable evaluation tasks | 195 |

Every reference solution carries a **Hindi docstring**, so the model is
taught to *write* Hindi-commented code, not only to read Hindi
instructions. The pool is integrated into the corpus builder as
`instruction_hindi` and the corpus is rebuilt as a **new dataset version**
(`--dataset-version`), because the corpus contents changed.

The evaluation suite is deliberately tri-lingual: the same authored task
appears once per register, so the **English tasks are the control**. The
gap between the English score and the Hindi score is the number that says
what the model's ability to follow a Hindi instruction actually costs.
The non-Python tasks are reported as `execution: unavailable`, never as
a score of zero.

One authored solution was wrong and was caught by the verification pass:
`is_perfect_number` counted the number itself among its own divisors. The
verification is now a test (`tests/training/test_hindi_corpus.py`), so the
bank cannot rot silently.

**The functional harness is validated before it judges any model.** The
MultiPL-E harness has the same guard, and the Hindi suite now has it too:
`scripts/validate_hindi_harness.py` pushes the **reference solutions**
through the exact production path - the real sandbox assembly, the real
WSL2 execution, the real executor - and requires every executable task to
pass. The measured result is **195/195**, with a rate of 1.0 in each of
the three registers (65 English, 65 Hindi, 65 Hinglish).

That validation found a real inconsistency on its first run: the reference
predictions file only carried the executable tasks, while the suite
carries all 246, and the executor rejected the gap. A harness that
cannot score a known-good answer is not a measuring instrument, so it was
fixed before any model output was judged by it.

### NEXT ACTION

Let the run finish, evaluate the checkpoints on the frozen 39-task suite,
the held-out suite and the new Hindi/Hinglish suite, and rebuild the
corpus with the Hindi pool for the next run.

Weakness targeted: the machine's reboots and the lock bug both cost runs
without producing a single training step.




---

## Entry 7 - 2026-11-24 - The "reboots" are the hypervisor powering the VM off

### WHAT WAS ACTUALLY HAPPENING

Every interruption in this programme was recorded as "the machine rebooted".
That description was wrong, and it sent the recovery design in the wrong
direction. The Windows System log settles it:

```
1074  The process qemu-ga.exe has initiated the power off of computer
      ANTCLOUD-UAGNTK on behalf of user NT AUTHORITY\SYSTEM for the
      following reason: Other (Planned) | Shutdown Type: power off
109   The kernel power manager has initiated a shutdown transition.
      Shutdown Reason: Kernel API
6006  The event log service was stopped.
```

`qemu-ga.exe` is the **QEMU guest agent**, which means this machine is a
**virtual machine** and the *host* is powering it off. It is not Windows
Update, not a driver crash, not a blue screen, and not the operator logging
off. The shutdown is clean and planned, from the hypervisor's side.

Measured power-off times (local):

| Local time | Event | Effect on the run |
|---|---|---|
| 2026-11-22 16:13 | `wininit.exe` (legacy API) | killed the v4 run |
| 2026-11-22 22:20 | `wininit.exe` (legacy API) | - |
| 2026-11-23 01:30 | `qemu-ga.exe` | **killed v5 at step 1639** |
| 2026-11-23 16:07 | `qemu-ga.exe` | - |
| 2026-11-23 17:04 | `wininit.exe` (legacy API) | - |
| 2026-11-23 21:27 | `qemu-ga.exe` | - |
| 2026-11-24 00:35 | `qemu-ga.exe` | **killed the resumed run at step 1534** |
| 2026-11-24 22:12 | (boot) | VM was **down for 21.6 hours** |

The trainer's last log line is timestamped `00:35:03` and the `1074` power-off
is at `00:35:04` - the trainer was killed *by* the power-off, not by a crash.
The supervisor logged no `trainer_exited` event, because `subprocess.run`
never returned: the process tree was destroyed from outside.

### WHY THIS CHANGES THE RECOVERY DESIGN

The expensive mistake was not the power-off. It was the **21.6 hours the VM
was up on 2026-11-23 with the training idle**, because the supervisor had
died with the first power-off and nothing restarted it. A 250-step checkpoint
interval protects the *weights*; it does nothing for the *idle time*.

So the recovery requirement is unchanged, but the target changed:

* A **Startup-folder launcher** fires on **user sign-in**. On this VM the
  boot is followed by a sign-in (the desktop session and the agent run inside
  it), so it is viable - but it needs an explicit user decision, because it
  is a persistent registration outside the project directory.
* A **SYSTEM at-startup scheduled task** fires on boot with no sign-in, but
  it needs an elevated PowerShell, and this session is not an administrator.
* The **agent session itself** is now a third mechanism and the cheapest
  one: when the VM comes back, the goal resumes this session, and the
  recovery procedure below is the first thing it does.

### RECOVERY PROCEDURE (do this first, every time)

1. `Get-CimInstance Win32_OperatingSystem | Select LastBootUpTime` - if the
   boot time is newer than the last log line in
   `studio/workspace/runs/phase8-multilang-132m-pretrain-v5/train_log.jsonl`,
   the VM was powered off and the run is dead.
2. Check for live processes: `Get-Process python`. Zero python processes and
   a stale `trainer.lock` means nothing is training.
3. Relaunch the supervisor **with the same run id**. It resumes from the
   newest *loadable* checkpoint with optimiser state, and `RunLock` reclaims
   the stale lock:

   ```powershell
   $proj = 'C:\Users\Antplay\NYXO-CODE'
   $a = @("$proj\scripts\run_phase8_pretrain.py",
     '--config',"$proj\configs\model\modern_132m_ctx1024.json",
     '--dataset-dir',"$proj\studio\workspace\datasets\nyxo-code-multilang-corpus-v1",
     '--tokenizer',"$proj\configs\tokenizer\phase8_byte_level_bpe_32k_v1",
     '--steps','12000','--run-id','phase8-multilang-132m-pretrain-v5',
     '--max-tokens-per-batch','32768','--max-records-per-batch','512','--bucket-tokens','64',
     '--learning-rate','3e-4','--warmup-steps','300','--checkpoint-interval','250',
     '--validation-interval','500','--keep-last-checkpoints','24','--min-free-disk','4000000000',
     '--max-restarts','200','--restart-delay','10')
   Start-Process -FilePath "$proj\.venv\Scripts\python.exe" -ArgumentList $a `
     -WorkingDirectory $proj -WindowStyle Hidden -PassThru `
     -RedirectStandardOutput "$proj\studio\workspace\supervisor\phase8-v5.out.log" `
     -RedirectStandardError  "$proj\studio\workspace\supervisor\phase8-v5.err.log"
   ```

4. Confirm it stepped: the `train_log.jsonl` must show a `resumed` event
   with `optimizer_restored: true`, then a `step` event whose `step` is the
   checkpoint step + 1 and whose `tokens_seen` continues from the
   checkpoint's `tokens_seen`.

### TRAINING STATUS

| Field | Value |
|---|---|
| Run | `phase8-multilang-132m-pretrain-v5` |
| Parameters | 151,028,992 |
| Best checkpoint so far | step 1500, validation loss **2.5507** |
| Steps completed | 1,639 (step 1500 checkpointed, 1534 reached before the power-off) |
| Tokens consumed | 47,572,495 of 160,235,224 train tokens (29.7 % of epoch 0) |
| Train loss | 14.901 at step 1 -> 2.040 at step 1639 |
| Validation loss | 3.875 (500) -> 2.896 (1000) -> **2.551 (1500)** |
| Throughput | 15,000-19,000 tok/s, 1-2 s/step when the GPU is free |
| ETA | ~5.2 h of *uptime* for the remaining 10,361 steps - but uptime is not guaranteed |

### A MEASURED WARNING ABOUT GPU CONTENTION

On 2026-11-24 00:27 the run was resumed while an unrelated application held
the GPU at 92-100 % utilisation (4,561 MiB of 12,227 MiB, `UnrealEditor`).
The first steps took **74 seconds each** (356 tok/s) - forty times slower
than the 15,000-19,000 tok/s the same configuration reached on 2026-11-22.
The rate recovered to 1-2 s/step only after that application exited.

The trainer and the evaluation share one GPU with 12,227 MiB, and the
trainer's caching allocator reserves ~7,572 MiB of it. The evaluation
therefore fits alongside the trainer **only when the GPU is otherwise
idle**; with another application resident, the evaluator OOMs first and the
trainer is the one that must not be disturbed.

### BENCHMARK STATUS

The only measured Phase-8 functional result is still **2/39** on the frozen
suite, at step 250. The step-1500 checkpoint is being scored now. The
held-out executor (`scripts/evaluate_heldout_functional.py`) has been
committed with a test suite that pins the protocol, and the reference
solutions are re-validated against it after every change to it.

### NEXT ACTION

Keep the run alive across power-offs, and measure the step-1500 checkpoint
on all three suites. The bar to beat is unchanged: **5/39 frozen, 13/302
held-out strict, 14/302 name-agnostic** (Phase-7 cycle 15).


---

## Entry 8 - 2026-11-29 to 2026-11-30 - Two defects in the evaluation harness, and a resume that no longer scales

### WHY THIS ENTRY EXISTS

Entry 7 measured the Phase-8 model at **2/39** on the frozen suite and
wrote that the number was "not competitive". That number was wrong, and
so was the reasoning attached to it. The model was never asked the question
the score claims to answer. Two separate defects sat between the
checkpoint and the scoreboard, and each of them was large enough to hide
the model entirely.

Both defects were in the **evaluation** path, not in the training path, so
no weight was ever affected by them. The training loss, the token counts
and the checkpoints are unaffected; every *functional score* measured
before this entry is void and is kept in the repository under a name that
says so.

### DEFECT 1: THE SCORED STRING CONTAINED THE PROMPT

The Phase-7 protocol scores **the continuation**, because the solution of
an instruction-mode task is the code the model wrote and not the
instruction it was given. `scripts/evaluate_python_dev.py` does this
correctly:

```python
raw_ids = generated[0, len(prompt_ids):].tolist()   # line 176
completion = tokenizer.decode(new_ids)
```

The modern path did not. `generate_batch` returned
`tokenizer.decode(tokens)` where `tokens` was the **whole sequence**,
prompt included:

```python
sequences[row] = [bos] + prompt + generated
texts.append(tokenizer.decode(tokens))       # the prompt is still in there
```

Every instruction-mode completion therefore began with the prompt
template, so the scored program was

```
### Instruction:
Write a Python function subtract(a, b) ...
### Input:
### Response:

def subtract(a, b): ...
```

which is not Python. **35 of the 39 frozen-suite failures were parse
failures of exactly this shape.** The completions looked like nonsense
because the thing being parsed was nonsense.

The fix returns the continuation and the full sequence separately
(`GenerationOutput.texts` and `GenerationOutput.full_texts`), and the
regression test in `tests/model/test_modern_transformer.py` pins the
distinction.

**Entry 6's "stripping the echoed prompt does not help" conclusion was an
artefact of the same defect.** That check applied a text *normalisation* to
the recorded completion and compared the result with a syntax check that
had also been run on the *un-stripped* string. The two numbers were not
comparable, so the conclusion drawn from them was not sound. The
correction is at the source, not in the harness, and the artefact
directory now names the invalid measurements explicitly.

### DEFECT 2: THE BATCH WAS RIGHT PADDED AND THE LOGITS WERE READ AT THE END

With the prompt removed, the model scored **0/39** and 11 of the 39
completions were **empty**. Empty completions with
`immediate_eos: false` and a full 140-token budget mean the model
generated something that decoded to nothing: **padding**.

The cause is the batching. `generate_batch` right-pads the batch to the
longest prompt and then reads the logits at the end of the padded
tensor:

```python
input_ids = torch.full((len(sequences), max_len), 0, ...)   # right padding
logits = model(input_ids).logits[:, -1, :]                 # the padded end
```

For every row whose prompt is shorter than the longest one in its batch,
the last position of the tensor is a **padding token**, so the model was
continuing from a context that ends in padding - a context it has never
seen in training, because padding is masked out of the loss. It answered
with padding, and padding decodes to the empty string.

This was measured, not assumed. Re-running the old implementation with a
short prompt alone and the same prompt next to a longer one:

```
short alone      : [2, 11, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13]
short in a batch : [2, 11, 12, 13,  0,  0,  0,  0,  0,  0,  0,  0]
identical?       : False
padding token in the batched continuation? True
```

The Phase-7 evaluation was never affected: it generated **one prompt at a
time**, so there was no padding and no batch. The Phase-8 evaluation used
a batch of 4, so **every short prompt in every batch was generated from a
corrupted context**. The two models were never being compared on the same
question.

The fix keeps the batch right padded - which is what the training path
does, and it keeps the rotary positions equal to the ones the model was
trained with - and instead reads each row's logits at **its own last real
token**, writing each new token into **its own next position**. Causal
attention means the padding after a row's real tokens cannot influence
them, so no attention mask is needed and the fast kernel is kept.

### THE MEASURED EFFECT

| Measurement | prompt included | continuation only | continuation only, padding fixed |
|---|---|---|---|
| Frozen 39, functional | 2/39 | 0/39 | see the table below |
| Frozen 39, syntax valid | 4/39 | 24/39 | see the table below |
| Frozen 39, non-empty | 39/39 | 28/39 | see the table below |
| Mean generated tokens | 147.18 | 62.00 | see the table below |

The "syntax valid" metric was also flattering the model, because an empty
string parses as valid Python: `ast.parse("")` succeeds. Of the 24
"syntax valid" completions, 11 were empty strings. The metric counts an
empty completion as valid code, and the functional scorer counted it as a
failure.

### WHAT THE MODEL ACTUALLY DOES (step 1500, before the padding fix)

The completions are not random. The model's first token after a prompt is
right - `P(def) = 0.95` for an instruction prompt, with
`P(EOS) = 2.6e-06` - and the failures are specific:

* **the wrong identifier** (`NameError: name 'subtract' is not defined`):
  the model wrote the correct body under a different name, and 8 of the 39
  tasks failed this way;
* **the wrong function** (`def factorial` for a fizzbuzz task, `def
  find_indices` for a two-sum task): the instruction was not followed at
  all;
* **repetition degeneration** (`median = median(median)` until the budget
  runs out).

### A CORPUS PROPERTY THAT MAKES THE FIRST OF THOSE MORE LIKELY - AND THE COMPARISON THAT DISMISSES IT

The training corpus does **not** teach the model to copy the identifier it
is given. Measured over 4,000 sampled Python instruction records whose
response parses and defines a top-level function:

| | Value |
|---|---|
| Records with a parseable response defining a function | 2,911 |
| **Prompt states the identifier its own solution defines** | **1,455 (50.0 %)** |
| Prompt does not state it - the name is free | 1,456 (50.0 %) |

In half of the Python instruction data the prompt never names the function
that the answer defines, so the model is being taught that the name is a
free choice and that a plausible one should be invented. The frozen suite,
by contrast, asks for a specific identifier in 34 of its 39 tasks.

**This looks like the defect that separates Phase-8 from Phase-7, and it is
not.** The same statistic on the Phase-7 corpus - the one that produced the
5/39 model - is **lower**, not higher:

| Corpus | Prompt states the identifier |
|---|---|
| `nyxo-code-python-corpus-v11` (Phase-7, 5/39) | **41.5 %** (1,458 of 3,515) |
| `nyxo-code-python-corpus-v12` (Phase-7) | 41.5 % |
| `nyxo-code-multilang-corpus-v1` (Phase-8) | **50.0 %** (1,455 of 2,911) |

The Phase-7 model was trained on data that stated the identifier *less*
often and still scored 5/39. The identifier gap is therefore **not** what
separates the two models, and rebuilding the corpus to state it in every
instruction would cost the GPU time it deserves for no measured gain. The
augmentation was therefore **not** applied. That conclusion is the reason
the measurement was taken: without it, the corpus would have been rebuilt
and a run restarted on the strength of a hypothesis that the comparison
refutes.

What separates the models is more prosaic: Phase-8 was measured at step
2,000 of 12,000 with a training loss of 1.77, and its failures are
dominated by **repetition degeneration** (`line = line[6:]` repeated until
the budget runs out) and by **wrong function** - an instruction that was
not followed at all. Both are what an undertrained model does, and both
improve with training.

Other corpus properties were checked and are **sound**: no instruction
record has an empty response (0 of 17,797 in a 60,000-record sample), every
instruction prompt starts with `### Instruction:` and ends with
`### Response:`, and `text` is exactly `prompt + response` everywhere.

The authored Hindi/Hinglish bank does not have the identifier problem - its
instructions state the identifier and its signature
(`Write a Python function \`sum_even(numbers)\` with the signature
\`def sum_even(numbers):\``) - so the fix has a worked example in the
project already.

Other corpus properties were checked and are **sound**: no instruction
record has an empty response (0 of 17,797 in a 60,000-record sample), every
instruction prompt starts with `### Instruction:` and ends with
`### Response:`, and `text` is exactly `prompt + response` everywhere.

### THE RESUME NO LONGER SCALES WITH THE STEP COUNT

The trainer skipped the already-consumed batches **after** the factory had
built them, and building a batch costs about 50 ms. The cost of a resume
therefore grew linearly with the progress: 84 s at step 1500, and about
eight minutes by step 10,000 - charged against a machine whose uptime is
not guaranteed.

The batch factory now takes the resume cursor and drops the consumed
batches **before** it builds them. A factory that takes ``(epoch, start)``
promises to yield the epoch from ``start`` onwards, and the trainer then
does not skip them a second time.

| Resume to the first training step | Before | After |
|---|---|---|
| 2026-11-23 (step 1500) | 84.0 s | - |
| 2026-11-24 (step 1500) | 22.0 s | - |
| 2026-11-29 (step 1500) | 21.0 s | **19.0 s** |
| 2026-11-29 (step 1500, cursor-aware factory) | - | **19.0 s** |

The cost is now flat in the step count.

### THE VM

Entry 7 identified the power-offs as the hypervisor powering the machine
off. The pattern has since been confirmed twice over: the VM was **down
for 21.6 hours** on 2026-11-24, and **down for five days** from 2026-11-24
to 2026-11-29. The run reached step 2,199 of 12,000 during the windows
that were available.

### TRAINING STATUS

| Field | Value |
|---|---|
| Run | `phase8-multilang-132m-pretrain-v5` |
| Parameters | 151,028,992 |
| Newest resumable checkpoint | step 2000, with optimiser state |
| Steps completed | 2,199 |
| Tokens consumed | 63,769,217 of 160,235,224 (39.8 % of epoch 0) |
| Train loss | 14.901 at step 1 -> 1.766 at step 2199 |
| Validation loss | 3.875 (500) -> 2.896 (1000) -> 2.551 (1500) |
| Throughput | 17,000-19,200 tok/s, 1-2 s/step |
| Test suite | **694 passed**, 17 skipped |

### NEXT ACTION

Re-measure the checkpoints with the corrected generation, on the frozen
suite, the 302-task held-out split and the 246-task Hindi suite. The bar
to beat is unchanged: **5/39 frozen, 13/302 held-out strict, 14/302
name-agnostic** (Phase-7 cycle 15). Then decide, on the corrected
measurements, whether the corpus needs the identifier-stating treatment
before the run is scaled.

---

## Entry 9 - 2026-11-30 to 2026-12-01 - The GPU cannot be shared with the trainer, and the model is under-trained rather than mis-trained

### WHY THIS ENTRY EXISTS

The run reached step 3,046 of 12,000 and produced its **first functional pass
on the modern architecture** (1/39 at step 2,500). Three things had to be
established before that number could be trusted or acted on: that the step
2,500 checkpoint was measured with the corrected harness, that the evaluation
itself did not damage the training run, and that the reason the model still
fails is under-training rather than a defect in the corpus.

### THE EVALUATION WAS STARVING THE TRAINER - 8x TO 20x

Scoring the step-2,500 checkpoint on the frozen suite was launched on the GPU
while the trainer was running, expecting the two to share the card. They did
not share it; the trainer collapsed.

| Observation | While the eval ran |
|---|---|
| Trainer throughput | 17,400 tok/s -> **824 tok/s** (worst step) |
| Step wall-clock | 1.7 s -> **28 s** |
| GPU utilisation | 98 % -> 15 % |
| GPU memory in use | 8,829 MiB -> 11,512 MiB |

This is much worse than a fair two-way share of the card would explain.
Sharing a GPU between two processes time-slices the scheduler, which should
cost a factor of about two. The observed collapse is consistent with the
second process's allocations forcing the trainer's caching allocator into
repeated `cudaMalloc`/`cudaFree` cycles, which synchronise the device and
destroy the pipeline.

**Protocol adopted: no GPU evaluation may run while the trainer runs.** The
evaluation was killed and the trainer returned to 16,000 tok/s at 96 %
utilisation within seconds, having lost roughly 190 steps.

The alternative is to pause the trainer at a checkpoint boundary, evaluate at
full speed, and resume - the checkpoint interval is 250 steps, about seven
minutes of training. That protocol is reserved for the large suites (302
held-out tasks and 246 Hindi tasks), where the generation cost justifies
stopping the run.

### THE STEP 2,500 CHECKPOINT: 1/39 FUNCTIONAL, AND EVERY DIAGNOSTIC MOVING THE RIGHT WAY

`docs/evaluation/phase8-v5-step2500.json` and
`docs/evaluation/phase8-v5-step2500_functional.json`. Checkpoint SHA-256
`0ea3bbe75f7135bfd08d7b42d5a455f2bb593e6c0c1ceaf6a8c9b0627b0320e6`.

| Diagnostic | Step 2,000 | Step 2,500 |
|---|---|---|
| Functional | 0/39 | **1/39** |
| Syntax valid | 27/39 | 30/39 |
| Parse failures | 9 | 7 |
| Repetition > 10 % | 25/39 | 19/39 |
| **Identifier copied correctly** (27 tasks with a reference name) | 14/27 (51.9 %) | **16/27 (59.3 %)** |

The bar to beat is unchanged: **5/39** (Phase-7 cycle 15, 37/39 syntax). The
model is behind, but the gap is closing on every axis and the schedule is only
24 % complete.

### THE ACTUAL FAILURE MODE

For `py-basic-001` the prompt names the function and the model invents a
different one:

```
### Instruction:
Write a Python function subtract(a, b) that returns the first number minus the second.
### Input:
### Response:
```

```python
def multiply(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return a
    ...
```

The *arguments* are copied from the instruction; the *name* is not, and the
body is a near-nonsense shape. 11 of the 27 nameable tasks get the name
wrong.

### THE MIXTURE DILUTES THE NAME-COPYING SIGNAL 2.7x - MEASURED, AND DELIBERATELY NOT ACTED ON

A strided sample of 10,647 training records (every 60th line of the train
split) gives the mixture:

| Pool | Share | Prompts presenting a callable signature |
|---|---|---|
| `code` (tree-sitter units) | 65.2 % | 0.0 % |
| `instruction` | 29.7 % | 51.9 % |
| `continuation` | 4.7 % | 97.8 % |
| `task_pairs` | 0.3 % | 12.5 % |

So roughly **15 %** of the corpus supervises copying a requested identifier,
against **41.5 %** of the Phase-7 corpus that produced the 5/39 model. That
is a real 2.7x dilution, and it is the most likely reason the model behaves
this way.

It was still **not** acted on, for two measured reasons.

1. The corpus is not *missing* the signal, only diluting it: the identifier
   rate inside the Phase-8 instruction pool is **50.0 %**, higher than the
   Phase-7 corpus' 41.5 %. (This is the hypothesis that was measured and
   dismissed in entry 8.)
2. The dilution is **not** what is holding the model back right now. The
   name-copying rate rose from 51.9 % to 59.3 % over 500 steps with no corpus
   change at all, and the functional score rose from 0 to 1 over the same
   500 steps. Re-mixing the corpus would cost a full rebuild, a new token
   cache, and a restart of a run that is 24 % complete - hours of CPU and
   GPU to chase a trend that training is already producing on its own.

The dilution is recorded here so that the next corpus version is designed
with it in mind. The model is **under-trained**, not mis-trained.

### THE TOKEN CACHE KEY WAS COMPUTED AND THEN DISCARDED

While preparing the v3 cache for corpus v2, the cache builder reported
**638,778 records and 160,235,224 tokens** - the corpus v1 numbers, for a
corpus v2 that has 692,192 training records. It had not tokenised anything.
It had reused the existing cache.

The cause is in `src/training/modern/data.py`. The cache key covers the
source file's size and modification time, the tokenizer version and the
maximum sequence length, and it was applied like this:

```python
base = Path(cache_dir) / f"{source.stem}.{key}"   # -> train.a658dd295a1c9961
return base.with_suffix(".tokens.npy"), base.with_suffix(".meta.npz")
```

`Path.with_suffix` **replaces** the last dotted component. `train.a658dd295a1c9961`
became `train.tokens.npy`, so the key was computed and then thrown away, and
**one cache file served every corpus and every tokenizer**.

**What this would have cost.** The v3 run is a new vocabulary, so its token
ids are different. The trainer would have loaded the v1 cache and trained a
v3 embedding table on v1 token ids - a silent, total corruption that would
have looked like a training failure rather than a bug. The v1 run was not
affected: its cache was built from the same corpus with the same tokenizer,
so the reused file was the correct one by accident.

**Fixed** by appending the key with `Path.with_name`, which keeps it:
`train.a658dd295a1c9961.tokens.npy`. The existing, correct corpus v1 cache
was republished under its keyed name, so a restart does not pay to
re-tokenise 1.8 GB again. Five regression tests pin the behaviour: the key
is in the file name, the path is stable for one corpus and tokenizer, and it
changes when either the corpus or the tokenizer version changes - including
an end-to-end check that a cache built with one vocabulary is not read by
another.

### SOMETHING ELSE WAS USING THE GPU: UNREAL ENGINE 5.8

Two measurements that should have agreed did not, and the reason turned out
to be nothing to do with the project. `nvidia-smi` showed **89 % utilisation
and 229 W with no project process running at all**, and `nvidia-smi pmon`
named the culprit:

```
0  14432  C+G  79  0  -  -  -  -  UnrealEditor.exe
```

An Unreal Engine 5.8 editor session, with a Live Coding console attached -
so an active project, not a leftover background service. It was taking
**79 % of the card's SM time**.

This matters twice over:

* it confounded every timing taken while it was running - one identical
  model forward measured 188 ms with Unreal up and 61 ms with it gone;
* it made the "a concurrent evaluation starves the trainer" finding
  ambiguous, because the trainer's collapse could have been either cause.

**Nothing of the user's was touched.** Closing an editor with a live project
can lose unsaved work, so it was reported rather than acted on. It happened
to be closed by the time of the next measurement, and the clean numbers
below are from the quiet GPU.

The general lesson: **on this machine the GPU is shared with whatever else
the owner is running, and a benchmark that is not taken on a quiet card
measures the other process.** `docs/evaluation/` records the decoding
settings for every number, and from here on a throughput figure is only
quoted when the card was quiet.

### THE WATCHDOG RELAUNCHES THE TRAINER DURING A MANUAL PAUSE

Pausing the trainer by killing it does not work: the watchdog sees no
supervisor process and starts one within a minute, so the measurement runs
against a contended GPU. The pause has to be **announced** with the marker
the watchdog honours, and the marker has to be removed afterwards.

That is what `scripts/watchdog_phase8.ps1`'s `PAUSED` marker is for, and it
now appears in the watchdog's own log:

```
poll 12 : pause marker present (1 min old), not relaunching
```

A marker older than 30 minutes is treated as stale and removed, so a
power-off in the middle of a pause cannot silence the watchdog for good.

### CPU CONTENTION: THE TOKEN-CACHE BUILDER STARVES THE TRAINER

Building the v3 token cache runs the Rust tokenizer's `encode_batch`, which
**parallelises internally and took 29 threads** across this machine's 14
logical CPUs. The trainer needs only one or two cores for its data loader, but
the default fair-share scheduler on Windows did not give them to it.

| Token-cache builder priority | Trainer throughput |
|---|---|
| Normal | 4,514 - 6,849 tok/s |
| **BelowNormal** | **18,992 tok/s** |

Setting the builder's process class to `BelowNormal` restored the trainer to
full speed while the cache build continued - the build simply took longer. No
work was lost and the trainer stopped losing steps.

The general rule this establishes: **on this machine, anything CPU-heavy that
runs beside the trainer has to be explicitly de-prioritised.** The trainer is
GPU-bound, so it should always win the scheduler.

### THE HINDI SUITE IS NOT PROTECTED BY THE CONTAMINATION SCREEN - AND IT DOES NOT NEED TO BE, MEASURED

The contamination index protects the frozen 39-task benchmark, the 302-task
held-out split, MBPP and HumanEval. The **246-task Hindi/Hinglish suite is
not in it**, so its exposure had to be measured rather than assumed. It is
also the suite with the most reason for suspicion, because its 82 authored
tasks are the same content as the authored Hindi bank that the corpus
builder adds.

Measured, against both corpora:

| Check | Result |
|---|---|
| Authored bank records in corpus v1 | **0** (no `instruction_hindi` pool at all) |
| Authored bank records in corpus v2 | **0** of the 55,504 Hindi-pool records |
| Acquired Hindi pool records hitting a Hindi suite task at threshold 0.30 | **0 of 55,504** |
| Exact prompt matches with the Hindi suite | **0** |

The scan used the project's own `ContaminationIndex.scan` - the same
coverage/Jaccard rule and the same 0.30 threshold the builder applies to the
other protected sets - over every one of the 55,504 Hindi-pool records
against all 246 suite prompts and their expected solutions.

So the Hindi score is a generalisation number and not a training-on-test
number. The gap in the tooling - the suite being unprotected - is closed in
`src/training/data/contamination.py`, which now indexes it as well, so a
future corpus build is screened against it by construction. Corpus v2 needs
no rebuild: the measured exposure is zero, so screening it would drop
nothing.

### THE VM, AND WHAT NOW RESTARTS THE RUN

The machine rebooted again at 2026-11-30 23:43:51 local. The supervisor came
back by itself at 23:47:39 - four minutes after the boot - and resumed from
`checkpoint_step_0002500.pt` with its optimiser state intact, which confirms
the resume path end to end after a cold power-off.

**A 12.6-hour outage followed.** The VM booted at 2026-12-01 00:27:58, ran
the trainer for about 19 minutes to step 3,197, and was then powered off
again. It came back at 13:22:45 the same day. That single gap is longer
than all the training done in the preceding week, and it killed the trainer,
the supervisor, the watchdog and the v3 token-cache build at the same time.

The damage was bounded by design and by luck in equal measure:

| What was lost | What survived |
|---|---|
| 197 steps of training past the last checkpoint | `checkpoint_step_0003000.pt` and its optimiser state |
| the in-flight v3 token-cache build | the corpus, the keyed corpus v1 cache, all evaluation artefacts |
| the watchdog and the supervisor | every commit, and the corpus v2 build |

The trainer resumed at 19,247 tok/s straight after the restart, because the
**keyed** token cache was found on disk and no re-tokenisation was needed -
which is the concrete payoff of fixing the cache key. On the previous
restart the same resume cost 7.5 minutes of re-tokenisation because the
cache file could not be found under its new name.

### WHAT NOW RESTARTS THE RUN
What brought it back was **not** an operating-system registration. There is
none: no scheduled task, no Startup-folder launcher, no `Run` registry entry
(`scripts/install_autoresume_task.ps1` remains written, dry-run verified and
**not installed** - installing it needs the owner's explicit approval, and
every previous answer was a timeout auto-selection rather than a decision).
The restart came from the session runtime restoring its background task list
and re-running the launch command after the desktop app auto-started at logon.

That is a useful but fragile mechanism: it needs the app to auto-start and
the session to be restored. A supervisor watchdog now runs inside the session
as a second line of defence - `scripts/watchdog_phase8.ps1` polls every 60
seconds and relaunches the supervisor if the supervisor process is gone. It
is **transient**: it writes only inside the project directory, registers
nothing with the operating system, and disappears with the process.

### THE NEXT RUN IS BEING PREPARED: v3 TOKENIZER, HINDI CORPUS, CORPUS v2

| Preparation | State |
|---|---|
| v3 tokenizer (`phase9-32k-v3`, 32,768 vocab, special ids 0-10 unchanged) | fitted, measured, committed |
| Hindi instruction corpus (66,486 records, Apache-2.0) | converted, licence recorded |
| `nyxo-code-multilang-corpus-v2` (Hindi pool + v1) | building |
| v3 token cache for corpus v2 | next |

The v3 vocabulary changes the tokenisation, so it invalidates every v1-tokenizer
checkpoint. The v5 run is therefore the architecture pilot on the old
vocabulary, and the Hindi-capable run on corpus v2 with the v3 tokenizer is a
separate line of work that starts from step 0.

### TRAINING STATUS

| Field | Value |
|---|---|
| Run | `phase8-multilang-132m-pretrain-v5` |
| Parameters | 151,028,992 |
| Newest resumable checkpoint | step 3000, with optimiser state |
| Steps completed | 3,046 of 12,000 (25.4 %) |
| Tokens consumed | 88,291,042 of 160,235,224 (55.1 % of epoch 0) |
| Train loss | 14.901 at step 1 -> 1.643 at step 3046 |
| Validation loss | 3.875 (500) -> 2.896 (1000) -> 2.551 (1500) -> 2.3146 (2500) |
| Throughput | ~16,000 tok/s, ~1.8 s/step, 96 % GPU utilisation |
| Remaining | ~9,000 steps, **~4.4 GPU-hours** |
| Test suite | **698 passed**, 17 skipped |

### NEXT ACTION

Let the run reach step 12,000, which is the only way to answer whether the
architecture beats the 5/39 bar. Score the checkpoints on the frozen suite at
the end of the schedule, and take the 302-task held-out and 246-task Hindi
suites at a checkpoint boundary with the trainer paused, since those need the
GPU and must not share it with the trainer.

Start the Hindi-capable run - v3 tokenizer, corpus v2, token cache - as soon
as the v5 run finishes and its result is recorded.

---

## Entry 10 - 2026-12-01 - The watchdog was restarting the trainer during the evaluation, and the evaluation could not survive a kill

### THE MEASUREMENTS THAT WERE WRONG, AND WHY

Two generation-path comparisons were recorded in this session, and **both were
confounded**. The uncached path measured 42.65 s and 59.02 s; the cached path
measured 183.75 s and 201.41 s. Both comparisons reported the cached path
**slower** than the uncached one, by a factor of 3.4 to 4.3 - which
contradicts what a key/value cache does to the arithmetic.

The cause was found in the watchdog log, not in the generator:

```
2026-12-01T10:19:13Z poll 26 : pause marker present (29 min old), not relaunching
2026-12-01T10:20:13Z poll 27 : pause marker is stale (30 min old), ignoring it
2026-12-01T10:21:14Z poll 28 : supervisor NOT running, relaunching
2026-12-01T10:21:14Z poll 28 : supervisor launched
```

The watchdog's stale-marker window was **30 minutes**. A three-suite
evaluation of the 39-task frozen suite, the 322-task held-out suite and the
246-task Hindi suite takes considerably longer than that. So the watchdog
declared the pause over **while the measurement was still running**, deleted
the marker and put the trainer back on the card.

The damage is measurable in the training log. The step that straddles the
relaunch:

| ts | step | tok/s |
|---|---|---|
| 10:33:49Z | 3,251 | **36.1** |

The trainer had been running at 17,400 tok/s before the pause and 16,768
tok/s after the resume. A step at 36 tok/s is the trainer and a GPU
evaluation sharing the card - the same collapse measured earlier in this
project (17,400 -> 824 tok/s).

So the cached path was never actually slower. **The comparison was measuring
contention, not the generator.** Both recorded comparisons are invalid and
are labelled as such.

The same defect explains the three evaluation failures. Every one of them
died partway through the held-out suite, with exit code `4294967295`
(0xFFFFFFFF) and **no traceback** - the signature of `TerminateProcess`,
not of a Python exception:

| run | started | died | tasks completed | exit |
|---|---|---|---|---|
| `nyxo_pause_eval.py` | 08:09:00Z | 08:32:24Z | 128/322 held-out | 4294967295 |
| `nyxo_measure_eval.py` #1 | 09:17:14Z | 09:24:29Z | 56/322 held-out | 4294967295 |
| `nyxo_measure_eval.py` #2 | 09:55:00Z | (power-off) | 322/322 held-out, Hindi lost | 4294967295 |

The Windows Application log holds **no** Python crash entry for any of them,
and the System log shows `nvlddmkm` driver resets in the same windows. The
evaluations were killed, not crashed.

### WHAT ELSE CONTRIBUTED: THE CARD IS SHARED, AND THE MACHINE REBOOTS

Two independent causes of the same symptom:

| cause | evidence | effect |
|---|---|---|
| watchdog relaunched the trainer mid-measurement | watchdog log, 10:20:13Z | 36 tok/s step; measurement invalid |
| Unreal Engine 5.8 on the same card | `nvidia-smi pmon`: `UnrealEditor.exe` | 79 % of SM time; every wall-clock number confounded |
| hypervisor power-off | Event ID 41, five times this session | trainer, evaluator and watchdog all die |

The power-offs are now: 23:43:51, 00:27:58 (-> 13:22:45, a **12.6-hour
outage**), 14:28:28, 15:16:52 and **17:56:40**. The last one cost 87 minutes
of wall clock and killed the in-flight evaluation.

### FIXES

**1. The pause marker now carries a heartbeat and an owner.**
`src/training/modern/pause.py` (new). The marker records the pid of the
process that holds the pause and is rewritten while the work proceeds. The
watchdog's rule is now:

* a marker whose **owner is alive** is never reclaimed, whatever its age;
* a marker whose owner is gone falls back to the age rule;
* a marker with no owner recorded (written by hand) falls back to the age
  rule, exactly as before.

The stale window also went from **30 minutes to 240** (a parameter,
`-StalePauseMinutes`), which alone covers a full three-suite evaluation.

**2. The evaluation is incremental and resumable.** `scripts/evaluate_modern.py`
now appends each batch's records to a per-suite `*_partial.jsonl` and takes
`--resume`, which reuses the tasks that are already there. A kill now costs
at most the batch in flight, instead of the whole suite. This is the fix for
the failure mode that actually destroyed three runs.

**3. A per-row bug in the repetition penalty was found by the new test.**
`_penalty_mask` applied the padding rule to the whole group using the
**first** row's prompt length, so a row longer than the group's first row
was wrongly penalised for the padding token. The rule is now per row. The
test that caught it is
`tests/model/test_generation_cache.py::test_penalty_mask_includes_the_padding_token_for_padded_rows`.

**4. The cached path's buffer is preallocated and written in place.**
`src/model/modern/attention.py`. The earlier implementation built the cache
with `torch.cat`, which allocates a new block every step, and `cudaFree` is
a device-wide synchronisation. The repetition penalty now uses a boolean
vocabulary mask instead of rebuilding a token list per step, which removed 16
host-to-device copies per step. A new test pins the property that matters:
the cache tensor objects are **the same objects** across steps, and the
`filled` counter grows.

**5. The generation-path comparison interleaves its rounds and reports the
minimum** of each path (`scripts/compare_generation_paths.py`), so an
intermittent competing GPU process cannot skew the result.

### TRAINING STATUS

| Field | Value |
|---|---|
| Run | `phase8-multilang-132m-pretrain-v5` |
| Parameters | 151,028,992 |
| Newest resumable checkpoint | step 3,250, with optimiser state |
| Steps completed | 3,271 of 12,000 (27.3 %) |
| Tokens consumed | 94,839,618 |
| Train loss | 1.6526 at step 3,383 (before the power-off); 1.8882 at step 3,271 (after the resume) |
| Throughput | **16,768 tok/s** after the resume, 98 % GPU utilisation |
| Test suite | **738 passed**, 17 skipped (was 729) |

### WHAT THE SURVIVING STEP-3,250 PREDICTIONS SAY

The power-off at 17:56:40 killed the Hindi suite, but the frozen and
held-out predictions had already been written to disk. Their local metrics:

| suite | tasks | syntax valid | non-empty | mean generated tokens |
|---|---|---|---|---|
| frozen benchmark | 39 | 31 (79.5 %) | 39 (100 %) | 49.56 |
| held-out | 322 | 141 (43.8 %) | 322 (100 %) | 45.84 |

The held-out syntax rate of **43.8 %** is far below the frozen suite's
79.5 %, and both are below the Phase-7 reference (94.87 % syntax on the
frozen suite). The held-out split is the harder set - it contains raw-code
HumanEval prompts and MBPP rows whose function names their prompts do not
state - so some of that gap is expected. The functional scores are what
decide it, and they are being scored now.

### NEXT ACTION

Re-run the comparison on a quiet card with the trainer paused and the fixed
watchdog in place, so the cached path's speed is measured rather than
assumed. Complete the Hindi suite, which is the only measurement that has
never been taken on any Phase-8 checkpoint.

Take the v5-versus-v3 decision: the v5 run cannot satisfy the Hindi
requirement, and a v3 run on corpus v2 answers the same architectural
question for about 1.6 GPU-hours more than finishing v5 does, while the v5
checkpoints and every measurement of them stay on disk as the pilot record.

### THE STEP-3,250 RESULTS, AND THE v5 -> v3 DECISION

The power-off at 17:56:40 killed the Hindi suite, but the frozen and held-out
predictions had already been written to disk, so they were scored.

| suite | tasks | functional | syntax valid | non-empty | mean generated tokens |
|---|---|---|---|---|---|
| frozen 39 | 39 | **3/39** (was 1/39) | 31/39 (was 30) | 39/39 | **49.56** (was 84.08) |
| held-out 302 | 302 | **6/302 strict, 8/302 name-agnostic** | 141/322 | 322/322 | 45.84 |
| Hindi 246 | 246 | not measured | — | — | — |

Failure stages: frozen `test 29 · parse 5 · exec 2` (was `parse 7`);
held-out `test 253 · exec 6 · parse 37`.

The held-out split had **never** been scored on model output for any Phase-8
checkpoint. It is now, and it is the first number of any kind for that
suite.

| held-out subset | tasks | strict | name-agnostic |
|---|---|---|---|
| authored | 48 | 3 | 3 |
| human-eval | 164 | 3 | 3 |
| mbpp | 90 | **0** | 2 |

**The MBPP zero is under-specification, not a copying failure.** 0 of the 90
MBPP prompts state the function name their test calls: the prompt reads
"Write a python function to find minimum sum of factors of a given number"
and the test calls `find_Min_Sum`. A name that was never given cannot be
copied. The name-agnostic 2/90 is the honest measure.

**The identifier-copying rate fell while the functional score rose.** The
figure already recorded for steps 2,000 and 2,500 (14/27 and 16/27) was
re-derived before being extended, by searching the rule space for the rule
that reproduces both values exactly. It is: the denominator is the 27 frozen
tasks whose reference solution defines at least one function name and is not
dunder-only, and a task counts when the model's completion contains a
`def <name>` whose name the reference also defines.

| checkpoint | identifier copied | strict (must parse) | mean tokens | functional |
|---|---|---|---|---|
| step 2,000 | 14/27 (51.9 %) | 10/27 | 87.90 | 0/39 |
| step 2,500 | 16/27 (59.3 %) | 12/27 | 84.08 | 1/39 |
| step 3,250 | **11/27 (40.7 %)** | 9/27 | **49.56** | **3/39** |

The generations show the mechanism. `py-arith-002` asks for
`fahrenheit_to_celsius(fahrenheit)`: at step 2,500 the model wrote
`def fahrenheit_to_celsius(celsius)` - right name, wrong body - and at step
3,250 it wrote `def celsius_to_celsius(fahrenheit)`. `py-algo-001` asks for
`binary_search(items, target)`: right name at step 2,500,
`def find_index(items, target)` at step 3,250.

**The model learned to stop early.** Mean completion length fell 41 % in 750
steps, repetition over 10 % fell from 19/39 to 10/39, and parse failures
fell from 7 to 5 - but a short answer leaves no room to settle on the name
the prompt asked for, so the model commits to a generic name it has seen
often (`find_index`, `print_prime`, `count_words`). The earlier reading -
"the copying rate is climbing on its own, 51.9 % -> 59.3 % over 500 steps,
so training is already producing it" - **does not hold at step 3,250**.

This is recorded as a regression because it is one. It does not change the
corpus decision: the identifier signal is present in the corpus
(50.0 % of the instruction pool states a callable signature against the
Phase-7 corpus' 41.5 %), so the corpus is diluting the signal, not missing
it. What it changes is that **mean completion length has to be tracked
alongside the copying rate**, because a model that keeps getting shorter
will keep failing on the 24 frozen tasks whose prompt does not state the
name.

### THE DECISION: v5 IS STOPPED, THE HINDI-CAPABLE v3 RUN STARTS

The v5 run was stopped at step 3,500 and the GPU was moved to
`phase9-multilang-132m-pretrain-v1`.

| | v5 (stopped) | v3 (running) |
|---|---|---|
| corpus | v1, 638,778 records, 160,235,224 tokens | **v2, 692,192 records, 180,625,424 tokens** |
| tokenizer | `phase8_byte_level_bpe_32k_v1` | **`phase9_byte_level_bpe_32k_v3`** |
| Hindi in training | **none** | 66,486 records, 20,704,324 tokens = **11.46 % of tokens** |
| Devanagari encoding | 0.6778 chars/token | **1.6162 chars/token (2.38x)** |
| schedule | 12,000 steps, 3,500 done | 12,000 steps, from 0 |
| remaining GPU-hours | 4.1 | 5.9 |

The reasoning:

1. **The v5 run cannot satisfy the Hindi requirement, and no amount of
   further training changes that.** Its tokenizer has no Devanagari coverage
   and its corpus has no Hindi pool. Every remaining GPU-hour spent on it
   buys a model that cannot be the deliverable.
2. **The v3 run answers the same architectural question.** Same
   architecture, same hyperparameters, same 12,000-step schedule. The only
   differences are the corpus and the vocabulary, so a v3 score at step
   12,000 is directly comparable to a v5 score at step 12,000.
3. **The information is not lost by stopping v5 early.** The step-3,250
   measurement - 3/39 frozen, 6/302 held-out strict, and the terseness
   finding - is recorded, and the v5 checkpoints stay on disk as the pilot's
   record.
4. **The cost is about 1.8 GPU-hours more than finishing v5**, and at the
   observed duty cycle (the hypervisor powers the VM off without warning,
   five times this session, once for 87 minutes) that difference is worth
   far less than the wall-clock it frees.

The switch is a decision about the *pilot*, not about the mission's
architecture or its mixture: the architecture, the schedule, the learning
rate and the optimiser are unchanged. The corpus and the vocabulary were
already built, measured, licence-checked and committed before this
decision, and the contamination index protects the Hindi suite from the v2
corpus by construction.

### TRAINING STATUS - the v3 run

| Field | Value |
|---|---|
| Run | `phase9-multilang-132m-pretrain-v1` |
| Corpus / tokenizer | corpus v2 / `phase9_byte_level_bpe_32k_v3` |
| Parameters | 151,028,992 |
| Steps completed | 84 of 12,000 at the time of writing |
| Train loss | 9.34 at step 29 -> 6.87 at step 84 |
| Throughput | 14,453 - 16,141 tok/s, 98 % GPU utilisation |
| Token cache | `train.64bdbc0d75267b44` - 692,192 records / 180,625,424 tokens, loaded in 82 s (no re-tokenisation) |
| Watchdog | `watchdog_phase8.ps1` repointed at this run, 240-minute stale window, owner-liveness check on the pause marker |
| Checkpoints kept | 8 (not 24) - 13.2 GB free on the disk, and a checkpoint pair is 1.49 GB |
| Test suite | **738 passed**, 17 skipped (was 729) |

### THE BATCHING FINDING: WHY THE CACHED GENERATOR WAS SLOWER

The third comparison on a quiet card (the trainer stopped, the pause marker
fresh, Unreal Editor not running) confirmed the direction that the two
confounded comparisons had suggested: the uncached path stayed at **59.0 s**
and the cached path needed **201.4 s**. So the cached path really was
slower, and the contention was not the only reason.

The reason is the batching, and it is measurable without touching the GPU.
The cached generator groups the rows of a batch by prompt length, so that
each group needs no padding in its cache. Batched in file order, the
prompts have almost all different lengths, so the groups are singletons:

| suite | cache groups | groups of size 1 | effective rows per group |
|---|---|---|---|
| frozen 39 | 37 | **35 (94.6 %)** | **1.05** |
| held-out 322 | 296 | **274 (92.6 %)** | **1.09** |

The uncached path always gets a batch of 8. The cached path was running
**8x more sequential decode steps**, each doing one eighth of the work - so
it was 8x more launch-bound and never got to save anything. The cache saves
arithmetic, and on this hardware the arithmetic was never the bottleneck.

`src/evaluation/batching.py` (new) implements the batching policy, with a
length-bucketed mode that merges the prompts that share a length: it lifts
the effective rows per cache group from 1.05 to **1.50** on the frozen suite
and from 1.09 to **2.25** on the held-out split. That is not enough to win,
because the prompts have 26 and 138 distinct lengths respectively.

**The real fix is a masked padded cache** - one cache per batch, with a
key-padding mask so that rows of different lengths can share it. It is not
implemented, because an explicit attention mask disables the FlashAttention
kernel and this project's trainer measured **238 tok/s against 7,248 tok/s**
when a mask was introduced. It is recorded as the specified next step.

**The operational consequence: the uncached generator is now the default.**
The two paths produce **39/39 identical token sequences** on the real
step-3,250 checkpoint, so the *scores* do not depend on which one is used -
only the speed does. `scripts/evaluate_modern.py` takes `--use-cache` to opt
into the cached one. The evaluation artefact now also records the
generator, the batch composition and the GPU contention, so a measurement
says what it was measured under.

### THE v3 PIPELINE IS VALIDATED END TO END

The first Phase-9 checkpoint (step 250 of 12,000) was evaluated on the
frozen suite, which exercises the v3 tokenizer, the corpus v2 pipeline, the
evaluation harness and the WSL2 functional scorer together.

| check | result |
|---|---|
| functional score | **0/39** (parse 30 · test 8 · exec 1) |
| empty completions | 0/39 |
| syntax valid | 8/39 |
| generated tokens | min 10, mean 62.2, max 140 |
| distinct completion prefixes | 33 of 39 - the prompt reaches the model |
| v3 tokenizer, Python round trip | `def add(a, b):\n    return a + b\n` -> 13 tokens -> identical |
| v3 tokenizer, Hindi round trip | `एक Python फंक्शन लिखो जो दो संख्याओं का योग लौटाए।` -> 34 tokens -> identical, **1.471 chars/token** |
| v3 tokenizer, Python density | 2.462 chars/token, against 0.6778 for v1 |

A step-250 checkpoint of a 12,000-step run is *expected* to be poor. What
matters is that it is poor the way an under-trained model is poor: it has
learned the shape of Python and not yet its content -

```python
def is_array(n):
    return " + 1
```

- and not the way a broken pipeline is poor. The completions are distinct
per prompt, the tokenizer round-trips both scripts exactly, and the
evaluation and the scorer both ran to completion.

The benchmark suite took **217 s** for 39 tasks, and the held-out suite was
stopped after 24 of 322 records. The reason is visible in the numbers: this
early checkpoint repeats to the 140-token cap on most tasks (max 140, mean
62.2), and the uncached generator's cost grows with the window. The
measurements worth taking are taken at a checkpoint that no longer repeats,
which is the step-2,500 one.

**The incremental evaluation did its job twice over.** The evaluation was
stopped mid-suite, and the 39 benchmark records and 24 held-out records
survived in `phase9-v3-step250_*_partial.jsonl`. The trainer then resumed
from the step-250 checkpoint rather than from step 0. Under the old
harness, stopping an evaluation lost the whole suite *and* the trainer's
progress since the last checkpoint.

### THE AUTO-RESUME REGISTRATION IS STILL NOT INSTALLED

It was put to the owner a fifth time. The answer came back **selected
automatically on a timeout, not confirmed**, so it has not been acted on:
installing a launcher in the Startup folder changes the machine's
configuration outside the project directory, and that is not done on an
answer the owner did not give.

The consequence is measured, not hypothetical: the hypervisor powered this
VM off without warning **five times** today - 23:43:51, 00:27:58 (a
**12.6-hour** outage), 14:28:28, 15:16:52 and 17:56:40 (an **87-minute**
outage) - and each one killed the trainer, the watchdog and any in-flight
measurement. The in-session watchdog is the only protection, and it dies
with the VM.

`scripts/install_autoresume_task.ps1` is written, dry-run verified and now
points at the v3 run. It needs one explicit "yes" to install.

### TRAINING STATUS - the v3 run

| Field | Value |
|---|---|
| Run | `phase9-multilang-132m-pretrain-v1` |
| Corpus / tokenizer | corpus v2 / `phase9_byte_level_bpe_32k_v3` |
| Parameters | 151,028,992 |
| Steps completed | 318 of 12,000 |
| Train loss | 9.34 at step 29 -> 4.15 at step 318 |
| Throughput | 17,687 tok/s, 98 % GPU utilisation |
| Checkpoints | step 250 (336.1 MB weights + 1,152.4 MB optimiser) |
| Disk | 13.1 GB free; 8 checkpoints kept, not 24, because a checkpoint pair is 1.49 GB |
| Test suite | **746 passed**, 17 skipped (was 738) |
| Commits | `edb2236` watchdog and evaluation fixes · `e3caf77` step-3,250 results and the v3 switch · `3aa050b` the batching finding and the default change |

---

## ENTRY 11 - THE OWNER DROPS HINDI: THE DELIVERABLE IS AN ENGLISH + CODE MODEL

**2026-12-01, about 19:40 local.**

The owner changed the objective: *"arre tu hindi chod na english aur coading
sikha bas usko"* - drop the Hindi, teach it English and coding, that is all.
No Hindi or Hinglish instruction understanding is claimed from this point on,
and none is measured.

### WHAT THAT REVERSES

Entry 10 of this log recorded the opposite decision: v5 was stopped at step
3,500 and the GPU was moved to the Hindi-capable v3 run (corpus v2, the v3
Devanagari tokenizer) **because** the mission required Hindi. With that
requirement gone, the v3 run has no reason to exist, and the run that does
have a reason to exist is the one that was stopped.

### THE SWITCH

| | v3 branch | **v5 branch (resumed)** |
|---|---|---|
| Run id | `phase9-multilang-132m-pretrain-v1` | `phase8-multilang-132m-pretrain-v5` |
| Corpus | v2 - 692,192 records, 180,625,424 tokens, 11.46 % Hindi | **v1 - 638,778 records, 160,235,224 tokens, no Hindi** |
| Tokenizer | `phase9_byte_level_bpe_32k_v3` | `phase8_byte_level_bpe_32k_v1` |
| Step reached | 1,000 of 12,000 | **3,500 of 12,000, resumed** |
| Best functional score | 2/39 frozen at step 1,000 | **3/39 frozen at step 3,250** |

v5 is **resumed, not restarted**: it is the English-only configuration, it was
3,500 steps further along, and it already holds the best valid Phase-8 result
in the project. A restart would have cost about 1.8 GPU-hours for a corpus
difference that a 39-task score cannot justify.

The resume was verified from the log, not assumed:

```
{"event": "resumed", "ts": "2026-12-01T14:13:41+00:00",
 "path": ".../phase8-multilang-132m-pretrain-v5/checkpoint_step_0003500.pt",
 "step": 3500, "tokens_seen": 101484675,
 "validation_loss": 2.2024016246866824, "optimizer_restored": true,
 "epoch": 0, "batch_cursor": 3500}
{"event": "step", "ts": "2026-12-01T14:13:46+00:00", "step": 3501,
 "train_loss": 1.626195, "tokens_per_second": 7508.0}
```

The token cache for corpus v1 was still on disk, so the resume took seconds and
no re-tokenisation happened.

### WHAT WAS STOPPED, AND WHAT WAS NOT

* The v3 run's three-suite evaluation was stopped mid-flight. The frozen-suite
  predictions had already been generated, so they were **scored** rather than
  thrown away: **2/39** at step 1,000 (parse 15, test 19, exec 3). The
  held-out suite was about 20 tasks into 302 and is **not** scored - a partial
  suite is not a score. The partial file is kept as it stands.
* The Hindi suite is **retired from the deliverable** and will no longer
  consume GPU time. The suite, its sandbox test plan, the authored Hindi
  corpus and the register instrument built for them all stay on disk, labelled
  as the record of the parked branch.
* **Nothing was deleted.** Corpus v2, the v3 tokenizer, the v3 token cache, the
  v3 checkpoints and every evaluation artefact of that branch remain on disk.
* The v5 watchdog and the v5 launch path are in place: `scripts/launch_phase8_v5_run.ps1`
  (new, resuming v5 with `--keep-last-checkpoints 8`), and the watchdog is
  running for `phase8-multilang-132m-pretrain-v5` with a 240-minute stale-pause
  window. `scripts/install_autoresume_task.ps1` was repointed at v5 and
  re-verified by dry run.

### WHAT THE PILOT IS FOR NOW

The pilot's job is to prove the architecture, the data pipeline and the
evaluation protocol before the 2-3B scaling run. One measurement from the
parked branch is worth carrying forward: corpus v2 differs from corpus v1 by
the Hindi pool **and** by a near-duplicate and contamination re-screening that
v1 never got, and the v3 branch reached 2/39 at step 1,000 where the v5 branch
was still at 0/39 at step 2,000. The v5 branch at step 1,000 was never
scored, so that comparison is not available and no conclusion is drawn from it.
The scaling run should use the **re-screened** corpus with the Hindi pool
removed; the pilot stays on v5.

### THE REMAINING DATA GAP - UNCHANGED BY THIS DECISION

Dropping Hindi does not touch the code-side gap. The corpus-v2 language-share
measurement still stands: **PowerShell 0.022 % of tokens** (42,000 tokens in
the whole corpus), C 0.524 %, CSS 0.971 %. With the Hindi requirement gone,
the 15-language coverage *is* the multilingual story, so the thin languages
matter more, not less. 136 candidate repositories for the thin languages were
discovered through the GitHub search API this session and are being screened
against the permissive allowlist with the project's own screener, which
verifies the licence text at a pinned commit rather than trusting the API's
own licence field.

---

## ENTRY 12 - THE OWNER PAUSES EVERYTHING

**2026-12-01, 19:55 local.** *"stop traning and tasks for sometime until i
say resume"*.

Everything is stopped and nothing is scheduled to wake up on its own:

| What | State |
|---|---|
| Watchdog | stopped (it would otherwise relaunch the supervisor within a minute) |
| Supervisor | stopped |
| Trainer | stopped, GPU idle at 743 MiB |
| Scheduled follow-up | cancelled - no self-check is armed |
| Licence screening | stopped at 122 of 221 rows; resumable with `--resume` |
| OS-level auto-resume | **not installed** - so a power-off does not restart anything, which is what "stop until I say resume" means |

### THE RESUME POINT IS VERIFIED, NOT ASSUMED

The run stopped at step 3,824 of 12,000. The resume point is the last
checkpoint written before the stop, and it was **loaded and checked** after
the trainer was down:

```
weights   : checkpoint_step_0003750.pt          352,459,905 bytes
             training_step 3750, tokens_seen 108,738,235
             sha256 cee4573ee8dae740cb90067033dc0d68... (matches the digest
             the trainer logged at write time)
optimiser : checkpoint_step_0003750_optimizer.pt 1,208,421,195 bytes
             loads with keys format / format_version / optimizer / metadata
```

74 steps (3,750 -> 3,824) are lost to the pause, about two and a half minutes
of training. Nothing else is lost.

### HOW TO RESUME

```powershell
# 1. the training run (resumes from the newest loadable checkpoint)
powershell -NoProfile -ExecutionPolicy Bypass -File `
  C:\Users\Antplay\NYXO-CODE\scripts\launch_phase8_v5_run.ps1

# 2. the watchdog, so a power-off does not cost the run
powershell -NoProfile -ExecutionPolicy Bypass -File `
  C:\Users\Antplay\NYXO-CODE\scripts\watchdog_phase8.ps1 `
  -RunId phase8-multilang-132m-pretrain-v5 -IntervalSeconds 60 `
  -DatasetVersion nyxo-code-multilang-corpus-v1 `
  -TokenizerVersion phase8_byte_level_bpe_32k_v1 -StalePauseMinutes 240 `
  -KeepLastCheckpoints 8
```

The supervisor takes a lock file and reclaims a stale one, so the leftover
`trainer.lock` from the stop is not a problem.

### A FLAKY TEST FOUND AND FIXED WHILE PAUSING

`tests/training/test_pause_marker.py::test_a_marker_whose_owner_is_gone_is_stale`
failed once and then passed. The cause was the test, not the rule: it expired
the marker with a **zero-second** window, and the system clock on Windows has
a resolution of about 15 ms, so a file written a moment ago can have an age of
exactly `0.0` and compare as *not* older than a zero-second window. The
production rule - a dead owner falls back to the age rule - is unchanged; the
test now backdates the marker instead, which tests the same rule without
depending on clock resolution. It has been run five times in a row since.

**Test suite: 752 passed, 17 skipped.**
