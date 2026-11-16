# Production Tokenizer Comparison

**Project:** NYXO-CODE
**Experiment date:** 2026-11-05
**Result file:** `studio/workspace/tokenizer_research/tokenizer_comparison.json`
**Decision status:** evidence only — the active tokenizer was **not** replaced

---

## 1. Question

The active tokenizer is a byte-level BPE with a 512-token vocabulary. It
compresses code at roughly 1.41 characters per token, so 91% of 500-character
repository chunks do not fit the 256-token context. This experiment measures
whether 8,192 / 16,384 / 24,576 / 32,768 vocabularies justify a future
replacement.

## 2. Method

- Corpus: `studio/workspace/tokenizer_research/`, assembled deterministically
  from completed, license-approved, non-excluded remote repositories with a
  reservoir cap of 1,200 samples per repository (seed 1337, 5% eval share).
- Training records: **67,322**; held-out records: **3,689** (evaluation capped
  at 6,000, all 3,689 used); training characters: **30,144,294**.
- Supplementary fixture: `tests/fixtures/tokenizer_samples.jsonl`, 28
  English/Hinglish/Devanagari instruction and Markdown samples, evaluated
  separately and never mixed into corpus metrics.
- Algorithm: byte-level BPE, `min_frequency=2`, candidates trained from scratch
  on the training records.
- Metrics: characters per token, unknown rate, round-trip accuracy,
  tokens per word/identifier, sequence-length distribution at 256 tokens,
  per-script compression, and training time.
- No production tokenizer, model config or checkpoint was modified.

## 3. Results

### 3.1 Main metrics

| Tokenizer | Actual vocab | Training | Chars/token | vs active | Unknown | Round-trip | ≤256 tokens | Tokens/identifier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Active | 512 | — | 1.4128 | 1.000× | 0.0% | 100% | 9.7% | 4.080 |
| Candidate | 8,192 | 18.7 s | 3.1977 | **2.263×** | 0.0% | 100% | **98.6%** | 1.662 |
| Candidate | 16,384 | 23.6 s | 3.4232 | 2.423× | 0.0% | 100% | 99.0% | 1.503 |
| Candidate | 24,576 | 26.9 s | 3.5217 | 2.493× | 0.0% | 100% | 99.3% | 1.439 |
| Candidate | 32,768 | 26.1 s | 3.5760 | 2.531× | 0.0% | 100% | 99.4% | 1.407 |

Unknown rate is 0% for every tokenizer because byte-level BPE has no
out-of-vocabulary fallback; round-trip fidelity is 100% in all cases.

### 3.2 Sequence lengths

| Tokenizer | p50 | p90 | p99 | Max | Corpus tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Active 512 | 323 | 370 | — | — | ~21.3M |
| 8,192 | 137 | 185 | — | — | ~9.43M |
| 16,384 | 128 | 174 | — | — | ~8.81M |
| 24,576 | 125 | 169 | — | — | ~8.56M |
| 32,768 | 123 | 166 | — | — | ~8.43M |

The active tokenizer's median chunk needs 323 tokens, so it cannot be trained
on with a 256-token context without discarding most data. An 8,192 vocabulary
reduces the median to 137 tokens and keeps 98.6% of chunks within context.

### 3.3 Script and fixture behaviour

Corpus compression by script (characters per token):

| Tokenizer | Latin | Devanagari |
| --- | ---: | ---: |
| Active 512 | 1.413 | 1.263 |
| 8,192 | 3.200 | 1.693 |
| 16,384 | 3.425 | 1.988 |
| 24,576 | 3.524 | 2.175 |
| 32,768 | 3.578 | 2.212 |

The coding corpus contains only 74 Devanagari chunks, so these numbers are
indicative, not representative. The supplementary fixture (English, Hinglish,
Devanagari) shows:

| Tokenizer | Overall chars/token | Latin | Hinglish | Devanagari |
| --- | ---: | ---: | ---: | ---: |
| Active 512 | 1.743 | 1.824 | 2.143 | 1.432 |
| 8,192 | 2.443 | 3.029 | 2.553 | 1.404 |
| 16,384 | 2.679 | 3.242 | 2.667 | 1.621 |
| 24,576 | 2.790 | 3.320 | 2.667 | 1.757 |
| 32,768 | 2.862 | 3.367 | 2.727 | 1.845 |

The 8,192 candidate is slightly worse than the active tokenizer on this tiny
Devanagari fixture (1.404 vs 1.432), which confirms that the corpus does not
contain enough Devanagari to tune script coverage. A multilingual decision
cannot be made from this experiment.

## 4. Model cost of a larger vocabulary

The Phase 5A model has 4,804,608 non-embedding parameters and a tied embedding
matrix of `vocab × 256`. Changing the vocabulary changes the model size:

| Vocabulary | Embedding parameters | Total parameters | Increase vs active |
| ---: | ---: | ---: | ---: |
| 512 (current) | 131,072 | 4,935,680 | 0 |
| 8,192 | 2,097,152 | 6,901,760 | +1,966,080 |
| 16,384 | 4,194,304 | 8,998,912 | +4,063,232 |
| 24,576 | 6,291,456 | 11,096,064 | +6,160,384 |
| 32,768 | 8,388,608 | 13,193,216 | +8,257,536 |

Any replacement requires a **new model configuration and training from
scratch**. The preserved 512-vocabulary checkpoints cannot be loaded into a
differently sized model, and the mission forbids pretending otherwise.

## 5. Recommendation (not an approval)

- **8,192** captures nearly all of the practical benefit: 2.26× compression,
  98.6% of chunks inside 256 tokens, median 137 tokens, for +1.97M parameters
  (total ≈ 6.90M).
- **16,384** buys a further 2.3% compression and 0.4 percentage points of
  context fit for another +2.1M parameters (total ≈ 9.00M).
- **24,576/32,768** show diminishing returns (2.49×/2.53×) and push the model
  to 11.1M/13.2M parameters, which is beyond the Phase 5A "5M" class and needs
  a separate capacity and compute decision.
- A defensible owner choice is **8,192 or 16,384**, with a new model config and
  fresh training. The choice depends on whether the goal is a compact 7M model
  or better code tokenization at ~9M parameters.

## 6. Constraints respected

- Active tokenizer artifact unchanged at
  `configs/tokenizer/phase2_byte_level_bpe_v0_1`.
- All preserved checkpoints unchanged.
- Candidate artifacts are isolated under
  `studio/workspace/tokenizer_research/candidates/vocab_*` and are research
  artifacts, not production replacements.
- No training run was started with any candidate tokenizer.
