# Phase 7 — Cycle 2: 8K vocabulary, fresh pretraining, prompt-masked instruction tuning

**Date:** 2026-11-06  
**Frozen baseline (512 vocab):** `studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt`  
**Frozen baseline SHA-256:** `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a` (verified unchanged)  
**Cycle 2 pretrain run:** `phase7-cycle2-8k-ba170e7334af`  
**Cycle 2 pretrain checkpoint:** `checkpoint_final.pt`, SHA-256 `cd4b897ede1c80dbb836007d985e2a30054162461a4b4225aba0abf7768c66aa`  
**Cycle 2 instruction run:** `phase7-cycle2-instruct-5b7ff4bc45c0`  
**Cycle 2 experimental best:** `checkpoint_best_step_00001708.pt`, SHA-256 `9aa0d41a34396211…` (full value in `run_summary.json`)

## Verdict

Cycle 2 is a **mixed result, not a promotion candidate**.

* On the 31 instruction tasks that are byte-identical across cycles, the 8K
  model with prompt-masked loss beats the Cycle 1 model: substantive responses
  38.7% → 54.8%, contract compliance 64.5% → 74.2%, delimiter balance
  32.3% → 45.2%.
* On the **identical 25-task regression suite**, Cycle 2 is a severe regression:
  non-empty 100% → 40%, contract compliance 88% → 36%. Most Python prompts
  produce an immediate end-of-sequence.
* No exact match, no expected-answer containment, and no parseable syntax on the
  regression suite. Functional pass rate remains unavailable (no sandbox).
* Instruction adherence (70.4%) is below the owner's 80% gate and the regression
  failure violates the "no severe regression" rule.

The regression loss is mostly caused by the 8K **pretrain** stage, not by the
fine-tune: the 8K pretrain checkpoint already returns empty output on 72% of the
regression prompts. One epoch of pretraining is not enough for this vocabulary.

## 1. Experiment identity

| Field | Pretrain | Instruction fine-tune |
| --- | --- | --- |
| Run ID | `phase7-cycle2-8k-ba170e7334af` | `phase7-cycle2-instruct-5b7ff4bc45c0` |
| Config hash | `ba170e7334afd7a2d8c85e3b8dd0f5bd085100d1b51bc938f83573c7cf471d86` | `5b7ff4bc45c04c1bce696f1885118ffe149290b6b8dc9ef918bda9d77eb2d0ae` |
| Initialisation | Fresh random weights (seed 7070) | Cycle 2 pretrain `checkpoint_final.pt` |
| Tokenizer | `phase7_byte_level_bpe_8k_v1`, vocab 8192, artifact `799eb62e…59f7` | same |
| Parameters | 6,901,760 (+1,966,080 vs 4,935,680 baseline) | same |
| Data | corpus-v2 train split, 156,959 sequences | 9,634 instruction + 4,000 replay; 2,302 validation |
| Epochs / steps | 1 epoch, **4,905/4,905** | 4 epochs, **1,708/1,708** |
| Batch / LR | 32, AdamW 3e-3, warmup 1,000 | 32, AdamW 1.5e-4, warmup 100 |
| Tokens processed | 11,342,679 | 5,159,564 |
| Duration | 367.3 s | 116.8 s |
| Peak CUDA allocated | 2,239,134,208 bytes | 2,371,968,512 bytes |
| Validation loss | 4.2655 (whole sequence) | 3.5345 → 2.4251 → 2.3349 → 2.2925 → **2.2779** (response-only) |
| Final train loss | ≈2.82 | 1.5127 (masked response loss) |

Per-token losses are **not comparable across tokenizers**. The 8K tokenizer
carries ≈3.12 characters per token versus ≈1.46 for the 512 tokenizer, so a
higher per-token loss can still mean a lower per-character loss.

## 2. What changed versus Cycle 1

1. **Tokenizer.** 8K byte-level BPE trained only on train-split text. Measured
   on 2,000 test-split samples and 500 identifiers: 1.4556 → 3.1225
   characters/token, 6.52 → 2.69 tokens/identifier, round-trip 99.95% for both,
   zero unknown tokens for both. Median sequence length dropped 168 → 77 tokens.
2. **Model.** Same architecture family, vocabulary-compatible fresh weights,
   6.9M parameters. No pretrained external weights; no old checkpoint was loaded
   into the new vocabulary.
3. **Loss masking.** Prompt tokens are removed from the loss (`-100`-equivalent
   pad masking), so the model is optimized only on the response. Cycle 1 trained
   on prompt + response and learned the template as much as the answer.
4. **Data.** `nyxo-code-instruct-v2-8k`: license/SPDX/generated-doc boilerplate
   filtered (78 responses), thin/link-list explanations filtered (92), kinds
   sampled toward 42/31/27% targets. Supply-limited: explanation reached 564
   examples, so the realised mix is 56.2% completion / 38.9% debugging / 4.7%
   explanation. No synthetic prose was fabricated; synthetic records remain
   operator-injection bugs, labelled `synthetic_bug`.

## 3. Instruction dataset (`nyxo-code-instruct-v2-8k`)

| Field | Value |
| --- | --- |
| Examples | 11,936 (9,634 train / 2,302 validation) |
| Sources | 20 train sources / 2 validation sources, source-disjoint |
| Kinds | completion 6,720; debugging 4,652; explanation 564 |
| Languages | TypeScript 6,232; Python 2,886; JavaScript 2,818 |
| Provenance | `source_derived` 7,284; `synthetic_bug` 4,652 |
| Manifest SHA-256 | `7975ce2de50d1aba717b3954e5dcdd902d20cd1ce4e660652f014766830258c2` |
| Train SHA-256 | `991f6957da314aa3d66ccf939201e10dd0456d6bedc054b8af747e4a3a22ae0b` |
| Validation SHA-256 | `0b3b411ccdefe2951a95b285017f2ed4538634076129df99bcd6a0ee21189f36` |

Only the frozen train split was read; the test split was never used to build
training data.

## 4. Evaluation — held-out instruction suite

Suite construction uses only test-split sources. Because the suite builder
tokenizes prompts, the 8K tokenizer produces a partly different task set from
Cycle 1 (31 of 54 task IDs identical). Cross-cycle comparisons below use those
31 identical prompts; in-cycle numbers use all 54.

### 4.1 All 54 tasks (8K suite, greedy, BOS + repetition penalty 1.1)

| Metric | 8K pretrain | Cycle 2 step 1281 | Cycle 2 step 1708 |
| --- | --- | --- | --- |
| Non-empty | 3.7% | 100% | 100% |
| Substantive | 3.7% | 59.3% | **61.1%** |
| Contract followed | 1.9% | 66.7% | **70.4%** |
| Degenerate repetition | 0.0% | 3.7% | 3.7% |
| Delimiter balance | 100% | 55.6% | 50.0% |
| Exact match | 0/54 | 0/54 | 0/54 |
| Expected contained | 0/54 | 0/54 | 0/54 |

By kind at step 1708: completion contract 100% / substantive 61.1%; debugging
contract 94.4% / substantive 83.3%; explanation contract 16.7% / substantive
38.9%.

### 4.2 Same 31 prompts as Cycle 1

| Metric | Cycle 1 (512 vocab) | Cycle 2 (8K, step 1708) |
| --- | --- | --- |
| Substantive | 38.7% | **54.8%** |
| Contract followed | 64.5% | **74.2%** |
| Delimiter balance | 32.3% | **45.2%** |
| Degenerate | 0.0% | 6.5% |

Response-token accuracy (teacher forced): 54.4% (Cycle 1) → **57.3%** (Cycle 2);
response-token loss 1.8918 → 2.2766 (different tokenizers, so loss is not
directly comparable).

## 5. Evaluation — published 25-task regression suite (identical tasks)

| Metric | 512 baseline | Cycle 1 step 1124 | 8K pretrain | Cycle 2 step 1708 |
| --- | --- | --- | --- | --- |
| Non-empty | 88% | 100% | 28% | 40% |
| Substantive | 72% | 76% | 4% | 12% |
| Contract followed | 88% | 88% | 28% | 36% |
| Parseable syntax | 20% | 0% | 0% | 0% |
| Delimiter balance | 36% | 16% | 84% | 84% |

This is a **severe regression**. It is dominated by empty output on Python
prompts; the model emits end-of-sequence immediately.

## 6. Decoding diagnostic (step 1708, both suites, fixed presets)

| Preset | Instruction contract | Regression non-empty | Regression contract |
| --- | --- | --- | --- |
| no BOS, penalty 1.0 | 63.0% | **64%** | **52%** |
| BOS, penalty 1.0 | 63.0% | 56% | 44% |
| BOS, penalty 1.1 (Cycle 1 preset) | **70.4%** | 40% | 36% |
| no BOS, penalty 1.1 | 64.8% | 40% | 36% |

Findings:

* Prepending `<bos>` to a mid-document snippet is out of distribution for this
  pretrain and increases empty completions.
* Repetition penalty 1.1 helps instruction-style answers but suppresses the
  repeated structural tokens (`}`, `)`, newlines) that raw code continuation
  needs.
* There is no single preset that is best for both roles. Instruction mode should
  use BOS + penalty 1.1; continuation mode should use no BOS and no penalty.
  Both are reported; the benchmark was not tuned per prompt.

## 7. Gate assessment

| Owner gate | Target | Cycle 2 | Status |
| --- | --- | --- | --- |
| Parseable syntax | ≥90% | 0% (0/5 checkable tasks) | **Not met** |
| Functional test pass | ≥70% | unavailable — no sandbox | **Unmeasured** |
| Instruction adherence | ≥80% | 70.4% | **Not met** |
| No severe regression | required | regression contract 88% → 36% | **Failed** |
| Baseline preserved | required | SHA unchanged | **Passed** |
| No checkpoint promotion without predefined-suite gain | required | nothing promoted | **Passed** |

## 8. Diagnosis

1. **One epoch of pretraining is insufficient.** 11.3M tokens over 6.9M
   parameters is far below the compute-per-parameter seen by the 512 baseline.
   The model has not learned reliable continuation, so fine-tuning cannot
   preserve what was never learned.
2. **The masked loss works as intended for instructions.** Substantive and
   contract rates on identical prompts rose sharply, and the template is copied
   less often. But it also removes the continuation signal, so replay matters;
   4,000 replay sequences were not enough to offset 9,634 masked examples.
3. **Explanation data is scarce.** 564 examples cannot teach explanation
   behaviour; the 16.7% contract rate reflects that, not just model size.
4. **The model is still too small for content-level correctness.** 0 exact and
   0 contained answers with ≈57% response-token accuracy is the expected
   outcome for a 6.9M-parameter model; format is learnable, content is not yet.
5. **Capacity of the evaluation.** Syntax and functional metrics are limited by
   one-line completions and the absence of a sandbox; they are reported as
   unavailable/zero rather than inferred.

## 9. Decision

* Cycle 2 **best experimental checkpoint**: `checkpoint_best_step_00001708.pt`
  (validation 2.2779, instruction contract 70.4%). It is **not promoted**; the
  frozen baseline remains the reference model.
* All checkpoints from both runs are retained. Nothing was deleted or
  overwritten.
* The 8K tokenizer is kept as the working vocabulary; the 512 baseline and its
  tokenizer remain frozen and loadable.
* The Cycle 1 claim "format learning, not coding skill" still holds.

## 10. Cycle 3 plan

1. **Continued pretraining** of the 8K model from `checkpoint_final.pt` for
   2–3 additional epochs (new run ID, optimizer state not reused), measuring
   corpus validation loss and the 25-task regression suite after each epoch.
   This targets the demonstrated continuation failure before any further
   instruction tuning.
2. **Instruction fine-tune** from the improved continuation checkpoint with a
   larger replay share (≥50%) and full-sequence loss on replay, prompt-masked
   loss on instruction data.
3. **Explanation data**: increase source coverage (more docstring-bearing
   samples per source) without fabricating prose; keep the shortfall documented.
4. **Evaluation**: same 54-task instruction suite, same 25-task regression suite,
   with both decoding presets reported. Promote only if instruction adherence
   and regression both improve over Cycle 2 with no gate regression.

## 11. Artifacts

* Run summaries: `studio/workspace/runs/phase7-cycle2-8k-ba170e7334af/run_summary.json`,
  `studio/workspace/runs/phase7-cycle2-instruct-5b7ff4bc45c0/run_summary.json`
* Evaluation JSON: `docs/evaluation/phase7-cycle2-v1_{pretrain_8k_step4905,cycle2_best_step1281,cycle2_best_step1708}.json`
* Summary: `docs/evaluation/phase7-cycle2-v1_summary.json`
* Representative outputs: `docs/evaluation/phase7-cycle2-v1_outputs.md`
* Decoding diagnostic: `docs/evaluation/phase7_cycle2_decoding_diagnostic.json`
* Tokenizer comparison: `docs/evaluation/phase7_cycle2_tokenizer_comparison.json`
* Dataset manifest: `studio/workspace/datasets/nyxo-code-instruct-v2-8k/manifest.json`

## 12. Non-claims

* No generated code was executed; no functional pass rate is claimed.
* Lower training loss is not treated as coding ability.
* The 8K model is not production-ready and does not yet meet the owner's gates.
* No imported repository code, setup script or package install was run.
