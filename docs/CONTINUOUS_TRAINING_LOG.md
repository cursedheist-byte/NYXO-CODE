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
