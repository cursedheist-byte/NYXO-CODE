# Phase 7 — Cycle 1: instruction fine-tuning and held-out evaluation

**Date:** 2026-11-06  
**Baseline checkpoint:** `studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt`  
**Baseline SHA-256:** `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a` (verified unchanged after the cycle)  
**Experimental checkpoint:** `studio/workspace/runs/phase7-cycle1-instruct-d949013b0b39/checkpoint_best_step_00001124.pt`  
**Experimental SHA-256:** `a13cd1ed914f2b89e720be87ac7030014382a49cfe275567f1bf8e62080d319d`

## Verdict

NYXO-CODE still cannot generate usable code. Cycle 1 produced the first
measurable behavioural change, but it is **format learning, not coding skill**.

What genuinely improved on the held-out instruction suite (54 tasks from frozen
test-split sources):

| Metric | Baseline | Cycle 1 (step 1124) |
| --- | --- | --- |
| Non-empty response | 15/54 (27.8%) | 53/54 (98.1%) |
| Output-contract compliance | 10/54 (18.5%) | 37/54 (68.5%) improved decoding; 40/54 (74.1%) legacy decoding |
| Degenerate repetition | 4/54 (7.4%) | 0/54 (0.0%) |
| Response-token accuracy (teacher forced) | 32.36% | 54.37% |
| Response-token loss | 3.0169 | 1.8918 |

What did **not** improve:

| Metric | Baseline | Cycle 1 |
| --- | --- | --- |
| Exact match, instruction suite | 0/54 | 0/54 |
| Expected answer contained, instruction suite | 0/54 | 0/54 |
| Exact match, 25-task regression suite | 0/25 | 0/25 |
| Parseable syntax, regression suite | 0/5 checkable | 0/5 checkable |
| Functional test pass rate | unavailable | unavailable (no sandbox) |

None of the owner's Phase 7 gates are met: syntax validity 0% (target ≥90%),
functional pass rate unmeasured (target ≥70%), instruction adherence 68.5–74.1%
(target ≥80%). No checkpoint was promoted and the baseline was not modified.

## 1. Training run

| Field | Value |
| --- | --- |
| Run ID | `phase7-cycle1-instruct-d949013b0b39` |
| Config hash | `d949013b0b390fc7b406a341c5319248b93d6116b45bb69d865442465fbf2f92` |
| Initialisation | Baseline `checkpoint_step_00004905.pt` (continued fine-tune) |
| Architecture | Unchanged: 4,935,680 params, 6 layers, 4 heads, hidden 256, FFN 1024, context 256, tied embeddings |
| Tokenizer | Unchanged: `phase2_byte_level_bpe_v0_1`, 512 vocab, artifact `cbc8a2ed…fc31` |
| Data | 6,964 instruction-train + 2,000 replay = 8,964 sequences; 1,036 instruction-validation |
| Epochs / steps | 4 epochs, 281 steps/epoch, **1,124/1,124** steps |
| Batch / LR | 32 sequences, AdamW, 1e-4 peak, 100-step warmup, linear decay, weight decay 0.01, grad clip 1.0 |
| Tokens processed | 7,337,420 |
| Duration | 90.4 s |
| Peak VRAM | 1,380.2 MB of 12,227 MB |
| Validation loss | 2.660161 → 1.292502 → 1.204264 → 1.168794 → **1.151826** |
| Final mean batch train loss | 1.571384 |
| Disk | 24,439,877,632 → 22,271,987,712 bytes free |

Checkpoints retained (none deleted or overwritten): `step_00000250`,
`best_step_00000281`, `step_00000500`, `best_step_00000562`,
`step_00000750`, `best_step_00000843`, `step_00001000`, `best_step_00001124`,
`final`. The baseline SHA-256 was verified identical before and after training
and its `.sha256` sidecar still matches.

## 2. Instruction dataset (`nyxo-code-instruct-v1`)

Built only from the frozen **train** split of `nyxo-code-coding-corpus-v2`
(sources 24, validation 2, test 18; source-disjoint).

| Field | Value |
| --- | --- |
| Examples | 8,000 (6,964 train / 1,036 validation) |
| Kinds | completion 5,613; debugging 1,966; explanation 421 |
| Languages | JavaScript 2,517; Python 1,944; TypeScript 3,539 |
| Provenance | `source_derived` 6,034 (docstrings/comments/line boundaries); `synthetic_bug` 1,966 (operator injection) |
| Manifest SHA-256 | `40abd89b43ab2c25ed157d82abdc50168ea3989f4921388920aa1b27cbd661ae` |
| Train file SHA-256 | `d7c011d9ea61450056584b9d6ba2586aef701c2ef52088399a1817bfa39563da` |
| Validation file SHA-256 | `f4344920b9b36cfcebec60cdfeed98c3db4a5717eb04477d352cc52789fff8e7` |

Synthetic bug examples are labelled `synthetic_bug` in every record and in the
manifest. No synthetic response is presented as repository text.

## 3. Evaluation design

Two suites, greedy decoding only, no generated code executed.

1. **Instruction suite — 54 tasks.** Built from frozen **test-split** samples
   with the same prompt template used in training (`### Instruction / ### Input
   / ### Response`). The instruction builder never read the test split, so
   these prompts and answers are unseen. 18 tasks per kind (completion,
   debugging, explanation), 6 per language per kind.
2. **Regression suite — 25 tasks.** The published corpus-v2 held-out suite
   (12 test-split completions + 13 original synthetic probes) used by
   `docs/CORPUS_V2_HELDOUT_EVALUATION.md`, included only to detect regressions.
3. **In-distribution diagnostic — 6 tasks** drawn from the instruction
   *validation* split (never trained on) to separate "cannot generalise" from
   "never learned the task".

Decoding configurations:

- `improved`: leading `<bos>` + repetition penalty 1.1, window 64 (matches how
  the fine-tune was trained).
- `legacy`: no BOS, no penalty — the historical published configuration.

Both configurations were applied uniformly to all tasks; nothing was tuned per
benchmark prompt.

Additional metric: **response-token loss/accuracy**, teacher-forced, computed
only over response tokens. Full-sequence loss is dominated by the long, highly
predictable prompt, so it cannot show whether the answer itself is learned.

## 4. Results

### 4.1 Loss (fixed samples)

Corpus figures use a deterministic 5,000 hash-ranked sample per split, not the
full split, so they are comparable across checkpoints but not to the published
full-split test loss.

| Checkpoint | Corpus val | Corpus test | Instruction val (full) | Response loss | Response acc |
| --- | --- | --- | --- | --- | --- |
| baseline_4905 | 3.037082 | 2.700740 | 2.660161 | 3.016857 | 32.36% |
| step 281 | 3.023285 | 2.668867 | 1.292502 | 2.119762 | 49.43% |
| step 562 | 3.015925 | 2.647676 | 1.204264 | 1.981056 | 52.46% |
| step 843 | 3.000174 | 2.630827 | 1.168794 | 1.923461 | 53.86% |
| step 1124 | 3.004199 | 2.629276 | 1.151826 | 1.891766 | 54.37% |

Response metrics use 1,036 validation examples / 33,456 response tokens. The
10.9-point jump in response accuracy after one epoch is the clearest evidence
that the model learned the response distribution; the remaining ~46% token error
is why full answers almost never match.

### 4.2 Instruction suite (54 held-out tasks)

| Checkpoint / decoding | Non-empty | Contract | Exact | First line | Contained | Degenerate |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline, legacy | 15/54 | 10/54 (18.5%) | 0/54 | 0/54 | 0/54 | 4/54 |
| Baseline, improved | 2/54 | 0/54 | 0/54 | 0/54 | 0/54 | 0/54 |
| Cycle1 281, improved | 54/54 | 38/54 (70.4%) | 0/54 | 0/54 | 0/54 | 0/54 |
| Cycle1 562, improved | 51/54 | 37/54 (68.5%) | 0/54 | 0/54 | 0/54 | 0/54 |
| Cycle1 843, improved | 52/54 | 37/54 (68.5%) | 0/54 | 0/54 | 0/54 | 0/54 |
| Cycle1 1124, improved | 53/54 | 37/54 (68.5%) | 0/54 | 0/54 | 0/54 | 0/54 |
| Cycle1 1124, legacy | 54/54 | 40/54 (74.1%) | 0/54 | 0/54 | 0/54 | 0/54 |

By kind (step 1124, improved): completion 17/18 contract; debugging 18/18;
explanation 2/18. By language: JavaScript 13/18, Python 12/18, TypeScript 12/18.

The decoding change is not a free improvement: BOS + penalty degrades the
untuned baseline (27.8% → 3.7% non-empty) because the baseline never saw this
prompt format. The gain from 18.5% to 68.5–74.1% therefore comes from the
fine-tune, not from decoding.

### 4.3 Regression suite (25 tasks)

| Checkpoint / decoding | Non-empty | Exact | Contained | Syntax (5 checkable) | Degenerate |
| --- | --- | --- | --- | --- | --- |
| Baseline, legacy | 92.0% | 0/25 | 0/25 | 0/5 | 6/25 |
| Baseline, improved | 88.0% | 0/25 | 0/25 | 1/5 | 2/25 |
| Cycle1 281, improved | 100% | 0/25 | 1/25 | 1/5 | 4/25 |
| Cycle1 562, improved | 100% | 0/25 | 2/25 | 0/5 | 6/25 |
| Cycle1 843, improved | 100% | 0/25 | 1/25 | 0/5 | 8/25 |
| Cycle1 1124, improved | 100% | 0/25 | 1/25 | 0/5 | 5/25 |
| Cycle1 1124, legacy | 100% | 0/25 | 0/25 | 0/5 | 7/25 |

No severe regression, but no capability gain on this suite either. Only five
tasks produce a standalone parseable snippet; TypeScript remains unmeasured
(no compiler). The single "contained" hint is incidental substring overlap, not
a correct answer.

### 4.4 What the outputs actually look like

Held-out instruction tasks (step 1124):

- completion: expected `import.meta.hot.accept()` → generated `return []`
- completion: expected `resumeMountClassInstance,` → generated `expectedProperties,`
- debugging: expected `if (newProps[propName] === undefined) {` → generated `if (!== 'ERER_EST') {`
- debugging: expected a long test title line → generated `return [0];`
- explanation: expected a docstring → generated `if (var 0; +== 0) {`
- explanation: expected a docstring → generated `const default = true;`

Regression probes (step 1124): `Write a Python function add(a, b)…` produced
`## Input:\n```python\n…` (template echo); `Find and fix the bug…` produced
`01\n   * [MDN Reference](…)`.

The model now emits *single code-like lines* instead of degenerate loops, but
the content is wrong and often syntactically invalid. It also leaks the training
template (`### Input:`) into unrelated prompts.

## 5. Diagnosis

1. **Teacher-forced gains do not yet transfer.** 54% token accuracy means a
   ~32-token answer has roughly 0.54³² ≈ 10⁻⁹ chance of matching exactly, so 0
   exact matches is expected, not a scoring bug.
2. **The 512-token vocabulary is the dominant bottleneck.** Identifiers are
   spelled character by character, so the model must learn spelling as well as
   structure. The audit measured 1.41 chars/token and +1.97M parameters for an
   8K vocabulary.
3. **Prompt tokens dominate the loss.** Full-sequence validation loss fell to
   1.15 mostly because the fixed template became predictable; response-only loss
   fell only 3.02 → 1.89.
4. **Explanation data is thin and noisy.** Only 421 of 8,000 examples are
   explanations, and docstring extraction pulled in licence headers and compiler
   directives. 10 of 54 held-out instruction tasks have licence/compiler text as
   the "expected" answer, so even a perfect model could not score well on them.
5. **Template leakage.** With only 2,000 replay sequences against 6,964
   instruction examples, the model starts every answer as if the prompt were an
   instruction, which is why unrelated probes emit `## Input:`.
6. **Context pressure.** Instruction prompts reach 252 tokens in a 256-token
   window, leaving little room to generate.

## 6. Checkpoint selection

Step 1124 is recorded as the current **experimental** best candidate: highest
response-token accuracy (54.37%), lowest response loss (1.8918), lowest sample
corpus test loss, and 74.1% contract compliance under legacy decoding. The
contract rate at step 281 (70.4%) differs by one task out of 54 and is treated
as noise.

Selection was based on held-out behavioural metrics, not on training loss alone.
It is **not a promotion**: the baseline remains the reference checkpoint, no
checkpoint was overwritten, and the model is not production-ready.

## 7. Owner target gates

| Gate | Target | Cycle 1 |
| --- | --- | --- |
| Syntax validity on representative code-generation benchmark | ≥90% | 0% (0/5 checkable; corpus completions mostly unparseable) |
| Functional test pass rate | ≥70% | unavailable — no sandbox |
| Instruction adherence | ≥80% | 68.5% (improved) / 74.1% (legacy) |
| No severe regression | required | No exact/syntax regression vs baseline; template leakage and +5-point repetition on some steps are noted |

## 8. Cycle 2 plan (next)

Ordered by measured impact:

1. **Tokenizer**: build an 8,192-vocab byte-level BPE artifact (separate file,
   baseline artifact untouched), retrain the tokenizer corpus, and create a new
   compatible model config (~6.9M params with tied embeddings). Never load the
   old checkpoint into the new vocabulary.
2. **Data**: re-segment corpus v3 so chunks respect grammar boundaries; rebuild
   the instruction set with balanced kinds (target ≥25% explanation), filtered
   to remove licence headers/compiler directives, and larger replay (≈30%).
3. **Objective**: weight response tokens in the loss (or train on
   prompt-masked sequences) so gradient focuses on answers rather than copying
   the template.
4. **Then** increase context to 512 and capacity only if the measured
   response-token accuracy justifies it.

No step of Cycle 2 may load the baseline checkpoint into a different vocabulary.

## 9. Artifacts

- Run directory: `studio/workspace/runs/phase7-cycle1-instruct-d949013b0b39/`
- Train log: `studio/workspace/runs/phase7-cycle1-train.log`
- Evaluation harness: `scripts/evaluate_cycle1.py`, `scripts/eval_cycle1_legacy_decoding.py`
- Results: `docs/evaluation/phase7-cycle1-v1_summary.json`,
  `docs/evaluation/phase7-cycle1-v1_<label>.json`,
  `docs/evaluation/phase7-cycle1-v1_cycle1_step1124_legacy.json`
- Representative outputs (85 records): `docs/evaluation/phase7-cycle1-v1_outputs.md`
- Evaluation log: `docs/evaluation/phase7_cycle1_eval.log`

## 10. Non-claims

- No generated code was executed; no functional correctness is claimed.
- TypeScript syntax was not measured.
- Exact-match and containment scores on the instruction suite are pessimistic
  because the extraction inherits licence/compiler noise and long test-fixture
  lines.
- The 5,000-sample corpus loss is a comparison instrument, not the published
  full-split metric.
- This cycle does not show that the model can write usable code, debug real
  programs, or follow arbitrary instructions reliably.
