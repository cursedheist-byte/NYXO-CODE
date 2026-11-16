# Phase 7 Cycle 4 — Corpus v3 rebuild and fresh pretraining

Status: **completed, gate FAILED, checkpoint NOT promoted**
Date: 2026-11-07
Run: `phase7-cycle4-8k-d7dc30e64d3d`

## 1. What was built

Corpus v3 (`nyxo-code-corpus-v3-8k`, dataset id `e47bd8d183ddff802fd64149b1386430`)
was rebuilt from the 60 existing pinned clones with syntax-aware extraction:

- Python: `ast` nodes (functions, async functions, classes, methods), decorators included.
- JavaScript/TypeScript: TypeScript 5.9.3 compiler API; functions, classes, methods,
  constructors, accessors, arrow functions, function expressions.
- One complete syntactic unit per record. `<eos>` only after the unit genuinely ends.
- Indentation, newlines and imports preserved. Top-level imports are prefixed only to
  top-level units (never to indented methods or class members).
- Units longer than the 256-token context are stored in `oversize.jsonl`, not truncated.
- Quality filter drops vendored `compiled/` directories and single-line minified files
  (longest line > 2,000 characters).
- Deduplication by SHA-256 of unit text; test > validation > train priority.

| Split | Repositories | Trainable records | Tokens | Including oversize |
|---|---|---|---|---|
| train | 24 | 266,758 | 25,002,860 | 351,833 |
| validation | 18 | 63,245 | 6,255,144 | 81,700 |
| test | 18 | 30,668 | 2,618,308 | 38,719 |
| total | 60 | 360,671 | 33,876,312 | 472,252 |

Oversize (retained, not trained in this 256-context experiment): 111,581 records.
Fit rate: 76.37%. Duplicates removed: 34,967.
Unit kinds: functions 122,661; methods 163,373; classes 29,790; arrow functions 27,004;
constructors 10,946; getters 11,368; setters 1,236; function expressions 1,031;
async functions 1,663.

## 2. Pre-training diagnostic

All 17 checks passed (`docs/evaluation/corpus_v3_diagnostic.json`):

- Repository-level split 24/18/18, no repository spans splits.
- Token sample: 56,940/56,940 records have exactly one `<bos>` and one `<eos>`;
  tokenizer round-trip 56,927/56,940 (99.98%).
- Python units reparse with `ast`: pass; JS/TS units end with `}` or `;`: pass.
- Source-span sample: 0 failures out of 3,000 after excluding minified bundles.
- Suspicious boundary endings: 321/360,671 (0.089%), versus 32.8% in the v2 chunk corpus.
- Python indentation preserved: 113,416/113,425 (99.99%).
- No mixed-scope import context: 0 violations.
- Median sequence length 80 tokens; p90 195; p99 249; max 256.

## 3. Training

- Fresh random initialization, seed 8080, 6,901,760 parameters, 8K tokenizer,
  256-token context, batch 32, AdamW lr 1e-3, warmup 500, grad clip 1.0.
- Planned 25,011 steps (3 epochs); stopped early at step 18,000 by validation plateau
  (patience 2), status `validation_plateau`.
- Tokens seen: 55,130,184. Elapsed: 1,193.7 s. Peak VRAM: ~2.3 GB.
- Best checkpoint: step 16,674, validation loss 2.7113.
- Final checkpoint: step 18,000, validation loss 2.7333.
- Training loss fell from 9.05 (random init) to ~1.51.

Note: an earlier attempt was terminated externally at step 12,400 when the app session
closed. It is preserved at `runs/phase7-cycle4-8k-d7dc30e64d3d-interrupted-20261106`.
The restarted run reproduced the step-1000 validation loss exactly (4.486429), confirming
determinism.

## 4. Gate evaluation (frozen 25-task regression suite)

| Model | Preset | Non-empty | Immediate EOS | Mean EOS prob |
|---|---|---|---|---|
| Cycle 4 best (16,674) | no_bos | 60% | 28% | 0.259 |
| Cycle 4 best (16,674) | bos | 56% | 28% | 0.268 |
| Cycle 4 final (18,000) | no_bos | 56% | 24% | 0.252 |
| Cycle 3 reference | bos | 76% | 20% | 0.179 |

Required gate: non-empty >= 90%, immediate EOS <= 5%, no major continuation regression.
**Result: FAILED on all three points.** Best non-empty is 16 points below the Cycle 3
reference; immediate EOS is 28% versus the 5% limit.

## 5. Root cause

`immediate_eos` occurs almost only on `code_completion` tasks: 7 of 12 completion tasks
(Python 3/4, JavaScript 2/4, TypeScript 2/4). Explanation, debugging, and generation tasks
produce non-empty output. Direct next-token probes show the model assigns 97–99.9%
probability to EOS after incomplete prefixes such as `else:\n` or `}\n`.

The corpus trains on self-contained samples: BOS, optionally imports, one complete unit,
EOS. The model never sees a sample that starts in the middle of a unit, so a prompt that is
a partial unit is out of distribution. It treats the prefix as a finished sample and emits
EOS. The v2 chunk corpus accidentally taught continuation by starting samples at arbitrary
offsets, which raised non-empty rates but produced broken samples and arbitrary EOS.
Cycle 4 fixed EOS semantics but removed continuation training.

Conclusion: corpus construction alone cannot fix this. Continuation and instruction
following must be trained explicitly with prompt-masked loss, where the prompt is a partial
unit or a natural-language instruction and the target is the completion. This is the basis
of the Python-first plan; no multilingual SFT is run.

## 6. Artifacts

- Best checkpoint: `studio/workspace/runs/phase7-cycle4-8k-d7dc30e64d3d/checkpoint_best_step_00016674.pt`
  SHA-256 `57c83f5b9e9f60cd8ee7fd9e5d9a0c548259f9b76757c54eb0c72acbacf3cd67`
- Final checkpoint: `.../checkpoint_final.pt`
  SHA-256 `94721500d919f296d86632ec6437fd6be5ca26e0559da203f2984a9938682a0d`
- Run summary: `.../run_summary.json`
- Gate report: `docs/evaluation/phase7_cycle4_pretrain_gates.json`
- Diagnostic: `docs/evaluation/corpus_v3_diagnostic.json`, `docs/PHASE_7_CORPUS_V3_DIAGNOSTIC.md`
- Dataset manifest: `studio/workspace/datasets/nyxo-code-corpus-v3-8k/manifest.json`
- First (unfiltered) v3 build preserved at `studio/workspace/datasets/nyxo-code-corpus-v3-8k-r1`

No checkpoint was promoted. Cycle 3 and Cycle 2 artifacts are unchanged.
