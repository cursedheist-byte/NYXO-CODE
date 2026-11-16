# Phase 7 — Strategy audit: why Cycle 2 improved format and damaged generation

**Date:** 2026-11-06
**Scope:** Cycle 1 (512-vocab SFT), Cycle 2 (8K pretrain + SFT), Cycle 3 pretrain diagnostic
**Method:** checkpoint inspection, tokenizer measurement, dataset audits, and a
first-token inference probe. No generated code was executed. No checkpoint was
promoted. No dataset or checkpoint was deleted or overwritten.

---

## 1. Direct answer to the owner's question

**We did not train in the wrong order.** Pretraining followed by instruction
tuning is the correct order. The experiment failed for two reasons:

1. **Insufficient and wrongly shaped pretraining data.** The corpus was built
   before the 8K tokenizer existed, under the 512-tokenizer's 256-token limit.
   That discarded 91.0% of extracted candidates and stored only 500-character
   fragments. Every fragment is terminated with `<eos>`, including 32.8% that
   end mid-line. The model therefore learned to stop in the middle of code.
2. **An instruction dataset that teaches a single-line answer format.** 98.6%
   of v2 responses are exactly one line, 64.6% of Python completion responses
   lost their original indentation, and only 4.4% of training examples are
   explanations. The model learned "one unindented line, newline, EOS".

So: **insufficient data + inappropriate training strategy**, not wrong order.
Lower training loss was real, but it measured the wrong thing.

---

## 2. What each cycle actually did

| | Cycle 1 | Cycle 2 pretrain | Cycle 2 SFT |
| --- | --- | --- | --- |
| Model | 512 vocab, 4,935,680 params | 8K vocab, 6,901,760 params | same as pretrain |
| Steps | 1,124 | 4,905 | 1,708 |
| Tokens | 7.34M (512 tokens) | 11.34M (8K tokens) | 5.16M |
| Epochs | 4 | 1 | 4 |
| Peak LR | 1e-4 | **3e-3** | 1.5e-4 |
| Loss mask | full sequence | full sequence | prompt tokens masked |
| Replay | 2,000 (22.3% of sequences) | n/a | 4,000 (29.3% of sequences, 68.1% of supervised tokens) |
| Validation | 2.6602 → 1.1518 | 4.2655 (measured once, at the end) | 3.5345 → 2.2779 |
| Run ID | `phase7-cycle1-instruct-d949013b0b39` | `phase7-cycle2-8k-ba170e7334af` | `phase7-cycle2-instruct-5b7ff4bc45c0` |

Checkpoint hashes (all retained, none overwritten):

| Checkpoint | SHA-256 |
| --- | --- |
| 512 baseline `checkpoint_step_00004905.pt` | `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a` |
| Cycle 2 pretrain `checkpoint_final.pt` | `cd4b897ede1c80dbb836007d985e2a30054162461a4b4225aba0abf7768c66aa` |
| Cycle 2 SFT `checkpoint_best_step_00001708.pt` | `9aa0d41a343962113f54cdb1d80ac1e71f29bc5614f789807326e0991d64fd3e` |
| Cycle 3 diagnostic `checkpoint_final.pt` | `0333c12deb6e7fb6f730a77485f27b26f5ba8cf9b35a5a115948777842d9c12b` |
| 8K tokenizer artifact | `799eb62e2b53c08d2609674323fbd14a67e1d6d4372cbeecd55b3e96efe659f7` |

---

## 3. Root cause of the empty-output / immediate-EOS regression

I measured the first generated token for every checkpoint on the 25-task
regression suite and the 54-task instruction suite, using the same BOS and
greedy settings as the evaluation. Raw evidence:
`docs/evaluation/phase7_first_token_diagnostic.json`.

| Checkpoint | Regression: EOS is the top token | Mean P(EOS) | Cycle-2-suite empty output |
| --- | ---: | ---: | ---: |
| 512 baseline (step 4905) | 8.0% | 0.058 | — |
| 512 Cycle 1 SFT (step 1124) | 0.0% | 0.013 | — |
| 8K pretrain (step 4905) | **20.0%** | **0.180** | — |
| 8K pretrain + 2 epochs (Cycle 3, step 9810) | **20.0%** | **0.179** | — |
| 8K Cycle 2 SFT (step 1708) | **24.0%** | **0.218** | 60.0% (6 EOS + 9 newline-then-EOS) |

The regression suite's 15/25 empty outputs decompose exactly as **6 immediate
EOS** and **9 outputs that are a single newline followed by EOS**. The
instruction suite is unaffected (0/54 empty) because it uses the training
template.

### Cause 1 — `<eos>` is appended to every fixed-size chunk (dominant)

The corpus stores 500-character fragments. Measured on all 196,200 records:

* 32.8% do not end with a newline; the most common final characters are `}`
  (55,900), `;` (42,090), `.` (19,914), `)` (13,863) and `,` (8,089).
* The pretraining loader calls `tokenizer.encode(text, add_special_tokens=True)`,
  which appends `<eos>` to every fragment.

EOS frequency per token is therefore a property of fragment length:

| Pretraining data | Tokens per sequence | `<eos>` per token |
| --- | ---: | ---: |
| 512 tokenizer | 166.6 | 0.60% |
| 8K tokenizer | 72.3 | **1.38%** |

The 8K tokenizer makes each fragment half as long in tokens, so the model sees
an EOS **2.3× more often** and sees it at arbitrary mid-code positions. The
first-token EOS rate rises from 8.0% to 20.0% and P(EOS) rises 3.1× (0.058 →
0.180). This is the origin of the behaviour.

Two extra pretraining epochs (Cycle 3) did **not** reduce it (20.0% → 20.0%;
P(EOS) 0.180 → 0.179). More of the same data teaches the same bad boundary.
This is a sequence-construction defect, not a data-volume problem alone.

### Cause 2 — SFT teaches "one line, newline, EOS"

Measured on the v2 train split (9,634 examples):

* **98.6%** of responses are exactly one line (mean 44.9 characters, 13.5
  tokens, median 12).
* The builder stores `response.strip()` and `text = prompt + response + "\n"`.
  Every Python completion response whose original line was indented lost that
  indentation: **940 / 1,456 = 64.6%**.
* 39.0% of examples are synthetic single-line operator-injection bugs.
* Explanations are **4.4%** of training data (564 / 11,936 overall) against a
  27% target.

The model never observed a multi-line answer or an indented Python block. It
learned the exact target pattern: emit one line, emit a newline, emit EOS. When
given a raw code prefix outside the template, it emits a newline and stops.
That is the 9-task behaviour, not a mysterious failure.

SFT also raises EOS density because responses are short: 7.40% of supervised
instruction tokens are EOS; mixed with replay the figure is 3.34% per epoch,
versus 1.38% in pretraining. The EOS prior rises **2.4×** during fine-tuning.

### Cause 3 — decoding applies repetition penalty to prompt tokens (secondary)

`src/model/generation.py:56-62` penalises every token in the last 64 positions
of the **prompt**, not only generated tokens. For code, the correct next token
often appears in the prompt (`return`, `}`, identifiers), so it is suppressed.
The penalty changes the argmax on 4–13% of tasks in the diagnostic. It is not
the main cause of empty output, but it is wrong for code continuation and
should be fixed (penalise generated tokens only).

### What is *not* broken (verified)

* **Prompt masking is correct.** Token-level prompt prefixes match the full
  sequence in 9,634/9,634 v2 examples and 6,964/6,964 v1 examples (0 boundary
  mismatches). The mask covers exactly the prompt targets; the first response
  token is supervised.
* **BOS handling is consistent.** Pretraining uses `[BOS] … [EOS]`; SFT uses
  the same; the "improved" decoding preset adds BOS and the "legacy" preset
  does not. The instruction suite's prompts are generated by the same builder
  functions as training, so template and inference match.
* **Causal masking and padding** are correct (explicit causal mask plus key
  padding mask).
* The regression suite deliberately uses raw-code prompts; it is a continuation
  test, not a template test. Its low scores are therefore a real continuation
  signal, not a prompt-format artifact.

---

## 4. Was pretraining sufficient?

No. But "more epochs" alone is not the fix.

| Measure | Value |
| --- | --- |
| 8K model total parameters | 6,901,760 (4,804,608 non-embedding) |
| Compute-optimal tokens (20 × params) | ≈138M |
| Cycle 2 pretraining tokens | 11.34M (8.2% of that) |
| After Cycle 3 diagnostic (+2 epochs) | 22.69M cumulative (16.4%) |
| 512 baseline tokens | 26.15M vs ≈98M optimal (26.7%) |
| Cycle 2 pretrain tokens/sequence | 72.3 (median 84, p90 112) |
| Maximum context | 256 tokens |

Loss is not comparable across tokenizers. Converted to bits per character on
the validation split (8K: 2.75 chars/token; 512: 1.41 chars/token):

| Model | Validation loss (nats/token) | Bits/character |
| --- | ---: | ---: |
| 512 baseline | 2.9820 | 3.05 |
| 8K Cycle 2 | 4.2655 | 2.24 |
| 8K Cycle 3 | 3.9002 | 2.04 |

Per character the 8K model is better calibrated than the 512 model, yet its
coding behaviour is worse. This is direct evidence that **loss alone must not
select checkpoints**. The 8K pretraining was also run at peak LR 3e-3 with a
1,000-step warmup and a single validation point at the end; the 512 baseline
used 3e-4. The higher LR is usable for a small model but was not justified by
an LR sweep, and the lack of intermediate validation hid the fact that the
model was fitting fragment endings.

---

## 5. Tokenizer review (real corpus measurements)

Source: `studio/workspace/tokenizer_research/tokenizer_comparison.json`
(67,322 train samples, 30.1M characters, 3,689 evaluation samples). All
candidates are byte-level BPE, unknown rate 0.0, round-trip 1.0.

| Vocab | Chars/token | Median tokens | Fit in 256 | Tokens/identifier | Devanagari chars/token |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 (baseline) | 1.413 | 323 | 9.65% | 4.08 | 1.263 |
| **8,192 (active)** | **3.198** | **137** | **98.59%** | **1.662** | **1.693** |
| 16,384 | 3.423 | 128 | 99.02% | 1.503 | 1.988 |
| 24,576 | 3.522 | 125 | 99.35% | 1.439 | 2.175 |
| 32,768 | 3.576 | 123 | 99.40% | 1.407 | 2.212 |

Conclusion: the 8K tokenizer is justified. It fixes almost all of the 512
model's context problem: +126% characters/token and −59% tokens per identifier
versus 512, while keeping 98.59% of samples inside 256 tokens (512 keeps 9.65%). Going to 16K buys only +7%
Latin compression but +18% Devanagari compression, at the cost of doubling the
tied embedding table (2.1M → 4.2M parameters on a 6.9M model). **Do not replace
the tokenizer now.** One honest limitation: the corpus contains only 74
Devanagari chunks, so Devanagari behaviour is essentially untrained; Hinglish in
Latin script is covered, Devanagari Hindi is not. This should be documented, not
hidden.

---

## 6. Why 91% of candidates were rejected for context length

This is exactly what the corpus report records
(`docs/CODING_CORPUS_QUALITY_REPORT.md`):

| Stage | Records |
| --- | ---: |
| Raw extracted 500-character chunks | 2,331,339 |
| Rejected `exceeds_context` (>256 tokens under the 512 tokenizer) | 2,121,993 (91.0%) |
| Passed context/language/category filters | 209,346 |
| Removed by deduplication | 13,146 |
| Retained in corpus v2 | 196,200 (8.4%) |

The median 500-character chunk is 323 tokens under the 512 tokenizer but 137
tokens under 8K. **The corpus was never re-filtered after the 8K tokenizer was
adopted.** Cycle 2 therefore trained the 8K model on the 8.4% subset selected
by the old tokenizer, and on 500-character fragments rather than complete
functions.

The rejected text is not stored (`raw/combined.jsonl` contains only the 209,346
context-passing records). However all 60 verified clones are still present at
their pinned commits under `studio/workspace/repos/<id>/repo` and are clean, so
the corpus can be rebuilt locally without network access or new external data.

---

## 7. Instruction dataset audit

| Property | v1 | v2 | Target / issue |
| --- | ---: | ---: | --- |
| Examples | 8,000 | 11,936 | — |
| Completion | 5,613 (70.2%) | 6,720 (56.3%) | — |
| Debugging | 1,966 (24.6%) | 4,652 (39.0%) | 100% synthetic single-line bug injection |
| Explanation | 421 (5.3%) | 564 (4.7%) | target 27% — **not met** |
| Single-line responses | — | 98.6% | no multi-line code ever demonstrated |
| Python completion indentation stripped | — | 64.6% | structurally invalid continuations |
| Mean response | — | 44.9 chars / 13.5 tokens | too short to teach code generation |
| Replay (by sequence) | 22.3% | 29.3% | — |
| Replay (by supervised token) | — | 68.1% | replay is not the weak side |
| EOS share of supervised tokens | — | 3.34% | 2.4× pretraining |

The v2 set is balanced only in *kind labels*. In content it is dominated by
single-line completion and synthetic single-line bug fixes, with almost no
explanations. The replay share by token is healthy; the problem is what the
instruction responses contain, not how much replay was mixed in.

---

## 8. Architecture and context assessment

* 6 layers, 4 heads, hidden 256, FFN 1024, context 256, tied embeddings,
  6.90M total parameters. Adequate for a pilot and within the 12GB budget
  (peak CUDA allocated 2.26GB).
* Context 256 is **not** the immediate blocker: instruction prompts average
  89.5 tokens (max 141) and the corpus fragments average 79.8 tokens. It does
  cap responses at 96–165 tokens and prevents multi-file tasks.
* Do **not** change architecture in the next cycle. Changing data, recipe and
  architecture at once would make the result uninterpretable. A 10M/512-context
  experiment is justified only after the data and recipe are fixed, and must be
  matched on tokens.

---

## 9. The three most important improvements

### Improvement 1 — Rebuild pretraining data as complete functions, with EOS only at true ends

Rebuild corpus v3 from the 60 local pinned clones using the **unchanged 8K
tokenizer**:

* Python: `ast`-level `FunctionDef` / `AsyncFunctionDef` / `ClassDef`.
* JS/TS: brace-balanced `function` declarations, arrow functions, class blocks.
* Keep complete units of 6–256 tokens. Do not truncate mid-statement. Drop
  units longer than 256 tokens and report the drop rate (run a bounded sample
  first; if more than 40% are dropped, evaluate 384/512 context separately).
* `<eos>` only at the end of a complete unit. **Never** append EOS at a fixed
  character boundary. Target: 0% of sequences ending mid-line (currently 32.8%).
* Preserve the existing source-disjoint 24/2/18 split; reuse the same split
  assignment seed and record a new dataset ID and manifest hashes.
* Target 60–100M training tokens for the first run (measured after extraction).
  At the measured 39.4k tokens/s this is 25–42 minutes per epoch.

**Why this first:** it is the only change that attacks the measured origin of
the regression (20% immediate EOS and P(EOS) 0.18 in the 8K pretrain vs 8% and
0.058 in the 512 baseline), and two extra epochs of the current data did not
change it.

### Improvement 2 — Rebuild SFT responses as multi-line, indentation-preserving code

* Responses must be complete blocks (function body, corrected function, whole
  class), not `line.strip()`. Preserve leading indentation.
* Minimum response length: median ≥ 8 lines or ≥ 60 tokens. Cap at 200 tokens.
* Explanation coverage ≥ 20% of examples, taken from real docstrings/comments.
  If the source cannot supply that many, report the achieved share; do not pad
  with synthetic prose.
* Debugging examples should show the full corrected block, not one line.
* Replay ≥ 50% of sequences from corpus v3 with **full-sequence loss** so raw
  continuation is directly optimised; instruction sequences remain
  prompt-masked.
* Lower LR to 2e-5–5e-5, 1–2 epochs, warmup 50.

**Why this second:** 98.6% single-line and 64.6% indentation loss are the
direct cause of the "one line then stop" behaviour; it cannot be fixed by more
pretraining.

### Improvement 3 — Measure code correctness, not loss; gate promotion on behaviour

* Add first-token EOS rate, completion length, and empty-output rate to every
  evaluation (implemented in `scripts/diagnose_first_token.py`).
* Add safe structural checks: Python `ast.parse` on the response and on
  `prompt + response`; JS/TS `node --check` (parsing only); AST-normalised
  match for Python; normalised token-overlap score for JS/TS.
* Checkpoint selection must require: instruction contract ≥ 80%, syntax ≥ 90%
  of checkable outputs, regression non-empty within 5 percentage points of the
  pretrain checkpoint, and no increase in immediate-EOS rate. Loss is a
  tie-breaker, never the sole criterion.
* Functional pass rate stays **unavailable** until an isolated sandbox exists.
  Parsing is safe; executing untrusted generated code on the host is not.
  If the owner wants functional gates, that requires a Docker/WSL2/VM decision
  (external resource) — do not fake it with a timeout-only subprocess.

Also fix the secondary decoding bug: apply repetition penalty only to tokens
generated in the current sequence, not to prompt tokens
(`src/model/generation.py:56-62`).

---

## 10. Exact next training configuration (proposed; awaiting owner approval)

### Stage 0 — Corpus v3 build (local, read-only on clones)

| Setting | Value |
| --- | --- |
| Source | 60 verified clones under `studio/workspace/repos/<id>/repo` at pinned commits |
| Tokenizer | `phase7_byte_level_bpe_8k_v1` (unchanged, artifact `799eb62e…`) |
| Unit | complete function / class / top-level block |
| Length | 6–256 tokens, no mid-statement truncation |
| EOS | only at true unit end |
| Split | same source-disjoint 24/2/18 assignment |
| Output | new dataset ID, `manifest.json` with extraction and drop statistics |
| Acceptance | 0% mid-line ends; ≥60M train tokens; manifest hashes recorded |

### Stage 1 — Pretrain from scratch (new model, same architecture)

| Setting | Value |
| --- | --- |
| Run ID | `phase7-cycle4-8k-<config-hash>` |
| Init | random, seed 8080 |
| Architecture | 6 layers, 4 heads, hidden 256, FFN 1024, ctx 256, tied embeddings |
| Params | 6,901,760 (unchanged) |
| Batch | 32 sequences |
| LR | 1e-3 peak, 500-step warmup, linear decay to 0 |
| Epochs | 3 (stop early if validation does not improve twice) |
| Validation | every 1,000 steps on 4,000 held-out sequences |
| Checkpoints | every 1,000 steps, all retained, sidecars |
| Gate before SFT | regression non-empty ≥ 90% and immediate-EOS ≤ 5% (no-BOS and BOS presets) |

### Stage 2 — SFT v3

| Setting | Value |
| --- | --- |
| Run ID | `phase7-cycle4-instruct-<config-hash>` |
| Init | best Stage 1 checkpoint |
| Data | multi-line instruction v3 + ≥50% v3 replay sequences |
| Loss | prompt-masked for instructions, full-sequence for replay |
| LR | 3e-5, warmup 50, 2 epochs, batch 32 |
| Checkpoints | every 250 steps, best by the composite gate in Improvement 3 |
| Promotion | only if all gates pass on the frozen 54-task and 25-task suites |

No tokenizer replacement, no parameter increase, no checkpoint deletion, and no
promotion in this plan. Every run gets a new ID, a config hash, a summary, and
a decision report.

---

## 11. What this audit did not do

* It did not modify or promote any checkpoint. The 512 baseline hash
  `767ee4b6…c89a` is unchanged; the Cycle 2 pretrain hash `cd4b897e…8c66aa` is
  unchanged.
* It did not execute generated code.
* It did not delete any dataset, report or checkpoint.
* It started one Cycle 3 continued-pretraining run (`phase7-cycle3-8k-f169f5781ea5`)
  seconds before this review was requested. Per the instruction not to terminate
  a running process, it was allowed to finish (9,810 steps, 575.8 s, validation
  4.0344 → 3.9002). Its result is recorded here as diagnostic evidence only; its
  checkpoints are retained but not promoted and no SFT was started from them.
* It did not rebuild corpus v3 yet; that requires owner approval of the plan.

---

## 12. Artifacts

| Artifact | Path |
| --- | --- |
| First-token diagnostic (5 checkpoints) | `docs/evaluation/phase7_first_token_diagnostic.json` |
| Diagnostic script | `scripts/diagnose_first_token.py` |
| Cycle 2 evaluation summary | `docs/evaluation/phase7-cycle2-v1_summary.json` |
| Tokenizer comparison | `studio/workspace/tokenizer_research/tokenizer_comparison.json` |
| Corpus quality report | `docs/CODING_CORPUS_QUALITY_REPORT.md` |
| Cycle 1 report | `docs/PHASE_7_CYCLE1_REPORT.md` |
| Cycle 2 report | `docs/PHASE_7_CYCLE2_REPORT.md` |
| Cycle 3 diagnostic run | `studio/workspace/runs/phase7-cycle3-8k-f169f5781ea5/` |
