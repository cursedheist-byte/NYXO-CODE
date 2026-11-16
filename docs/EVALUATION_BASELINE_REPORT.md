# Evaluation Baseline Report

**Date:** 2026-11-05
**Fixture set:** `core_v1` (10 tasks, SHA-256 `1c3fca3b6da3662886c0926fbbb36d000466eb1cc974b06da48ea72f6299a2b7`)
**Purpose:** Preserve the historical baseline for later comparison; no new model
has been trained or approved.

---

## 1. What was evaluated

Both evaluations used the same fixtures, tokenizer artifact
`configs/tokenizer/phase2_byte_level_bpe_v0_1` and the same runner. Generated
text was never executed on the host; `unit_test_pass_rate` is therefore `null`
for every task.

| Run | Checkpoint | Parameters | Training data | Steps |
| --- | --- | ---: | --- | ---: |
| Baseline | phase3 reference, step 2 | 495,104 | E2E Dataset v1 (11 records) | 2 |
| Phase 5A | `6311…/checkpoint_step_00000420_r1.pt` | 4,935,680 | NYXO-CODE-INITIAL-CORPUS v2 (1,050 records) | 420 |

## 2. Results

| Metric | Baseline | Phase 5A | Delta |
| --- | ---: | ---: | ---: |
| Validation loss | 5.808015 | **4.655018** | −1.153 |
| Perplexity | 332.96 | 105.11 | −227.85 |
| Exact match | 0.0% | 0.0% | 0 |
| Prefix match | 100% | 20% | −80 pp |
| Syntax rate | 66.67% | 11.11% | −55.56 pp |
| Unit-test pass rate | not measured | not measured | — |

Thresholds: loss regression ≤ 2% vs baseline, syntax rate ≥ 80%, exact match not
below baseline. Phase 5A passed the loss criterion and failed the syntax
criterion. Its output is not usable code.

### Per-category losses (Phase 5A)

| Category | Fixtures | Mean loss | Syntax rate |
| --- | ---: | ---: | ---: |
| Code completion | 2 | 5.063 | 0% |
| Code explanation | 1 | 5.340 | n/a |
| Debugging | 1 | 4.220 | 100% |
| Function generation | 1 | 4.578 | 0% |
| Instruction understanding | 1 | 5.083 | 0% |
| Multi-file understanding | 1 | 4.219 | 0% |
| Refactoring | 1 | 4.586 | 0% |
| Syntax correctness | 1 | 4.248 | 0% |
| Unit-test generation | 1 | 4.149 | 0% |

## 3. Interpretation

- Lower loss reflects exposure to the 1,050-record corpus, not capability. The
  model has 4.94M parameters and saw only 122,133 tokens.
- The syntax drop is real and must not be hidden: training on concatenated source
  chunks without task formatting teaches continuation, not code completion.
- Prefix match fell because the larger model diverges earlier from the expected
  continuation, even though its average token loss improved.
- No evaluation measured runtime correctness. Claims about "working code" are
  unsupported.

## 4. Comparison protocol for the expanded corpus

When an owner-approved training run exists, it must be evaluated with:

- the identical `core_v1` fixture file and therefore the same fixture hash,
- the identical runner and tokenizer artifact or an explicitly documented
  tokenizer change,
- the same thresholds,
- baseline deltas recorded against the Phase 5A numbers above, and
- an explicit statement that no generated code was executed.

Any new evaluation that uses different fixtures, categorisation or decoding
parameters is a separate result and must be labelled as such.

## 5. Status

No production training was started after this baseline. The final training
preflight is recorded in `docs/TRAINING_PREFLIGHT.md`; no checkpoint exists for
corpus v2 and no new evaluation has been run.
