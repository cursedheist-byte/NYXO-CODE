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
