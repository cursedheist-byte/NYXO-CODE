# Master Data and Training Audit

**Project:** NYXO-CODE
**Audit date:** 2026-11-05
**Auditor:** autonomous mission agent
**Status:** historical state verified; expanded-corpus work in progress (see §9)

This document audits the project as it existed before the repository-acquisition
mission and records exactly what was verified, how, and what remains open. It is
not a capability claim. Every number below was re-derived from the saved
artifacts, the Studio SQLite database, or the preserved checkpoint files; where a
number could not be reproduced it is labelled as unverified.

---

## 1. Scope and method

Evidence sources:

- Source tree under `src/`, `tests/`, `configs/`, `studio/`.
- Studio database `studio/workspace/studio.db` (tables `repositories`, `jobs`,
  `datasets`, `training_runs`, `checkpoints`, `evaluations`, `event_logs`).
- Immutable dataset directories under `studio/workspace/datasets/`.
- Training runs under `studio/workspace/runs/`.
- Preserved tokenizer artifact `configs/tokenizer/phase2_byte_level_bpe_v0_1`.
- Preserved checkpoint `checkpoints/phase3_reference_model.pt`.
- Evaluation fixtures `studio/eval/fixtures/core_v1.jsonl`.

No file was modified during the audit. Container hashes were recorded so later
work can prove that historical artifacts were not altered.

---

## 2. Code and specification inventory

| Area | Presence | Notes |
| --- | --- | --- |
| Specification set | Verified | 56 documents in `docs/`, including `MASTER_SPECIFICATION.md`, data/processing/licensing/evaluation specifications |
| Tokenizer module | Verified | `src/tokenizer/` (BPE trainer, serialization, special tokens, evaluation) |
| Model module | Verified | `src/model/` (decoder-only transformer, attention, FFN, embeddings, generation, checkpointing) |
| Training module | Verified | `src/training/` (config, checkpointing, data pipeline, splitting, deduplication) |
| Evaluation module | Verified | `src/evaluation/runner.py`; fixture task categories |
| Studio backend | Verified | FastAPI + SQLAlchemy + SQLite, loopback-only launcher |
| Studio frontend | Verified | React/Vite build served from `studio/frontend/dist` |
| Tests | Verified | `tests/` plus `studio/backend/tests/`; split suite reports 24 passing tests |

Empty packages `src/agent`, `src/inference`, `src/vision` exist as placeholders
only; they contain no implementation and are outside this mission's scope.

---

## 3. Datasets present before the acquisition mission

| Dataset | Version | Status | Records | Train | Validation | Test | Tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| E2E Dataset | 1 | frozen | 11 | 4 | 3 | 4 | 1,721 |
| NYXO-CODE-INITIAL-CORPUS | 1 | ready (superseded) | 1,050 | 290 | 58 | 702 | 152,523 |
| NYXO-CODE-INITIAL-CORPUS | 2 | frozen | 1,050 | 840 | 105 | 105 | 152,523 |

Verification:

- Version 2 was built with the corrected duplicate-aware, quota-filling splitter
  implemented in `src/training/data/splitting.py`. The 1,050 records divide into
  exactly 840 / 105 / 105, matching the 0.8 / 0.1 / 0.1 targets.
- Version 2 statistics (`statistics.json`) report 122,133 train tokens, 15,394
  validation tokens and 14,996 test tokens, totalling 152,523.
- Version 1 is preserved unchanged and still records the faulty 290 / 58 / 702
  split. It was not deleted, overwritten or re-frozen.
- Both versions reference owner approval `nyxo-owner-approval-2026-11-05-01`.
- Version 2 is frozen. Any expanded corpus must be a new dataset version.

Artifact hashes recorded on 2026-11-05:

| Artifact | SHA-256 |
| --- | --- |
| `datasets/924a.../split_assignment.json` | `13f615abca6d84d8…` |
| `datasets/924a.../deduplicated.jsonl` | `ff54ed0aef50a3ee…` |
| `datasets/924a.../manifest.json` | `13c5d5923f220b13…` |
| `datasets/924a.../statistics.json` | `56b97bbdd691090b…` |
| `studio/eval/fixtures/core_v1.jsonl` | `1c3fca3b6da3662886c0926fbbb36d000466eb1cc974b06da48ea72f6299a2b7` |

The fixture hash matches the `fixture_set_sha256` recorded in every evaluation,
so the evaluation set used historically is byte-identical to the fixture file on
disk today.

### Historical split behaviour

The original 290 / 58 / 702 outcome was caused by assigning split quotas at the
duplicate-group level instead of filling global quotas with atomic groups. The
corrected algorithm:

- computes global largest-remainder targets (840 / 105 / 105 for 1,050),
- treats exact and near-duplicate groups as atomic units,
- uses union-find to keep sources with cross-source duplicates together,
- backtracks to satisfy quotas exactly, and
- supports strict whole-repository isolation (`require_source_isolation`).

Coverage is validated: every retained sample maps to exactly one split, and the
build fails if any sample is unassigned or assigned twice.

---

## 4. Checkpoints

| Artifact | Parameters | Shape | SHA-256 | Status |
| --- | ---: | --- | --- | --- |
| `checkpoints/phase3_reference_model.pt` | 495,104 | 2 layers, 4 heads, hidden 128, FFN 512, context 256, vocab 512 | `326cab29fc5e462527a338593c6347e5149b60f4fae8b2d8547e396f147b67de` | Preserved |
| Phase 5A run checkpoints | 4,935,680 | 6 layers, 4 heads, hidden 256, FFN 1024, context 256, vocab 512, tied embeddings | per-step files in `studio/workspace/runs/6311…` | Preserved |

The 4,935,680-parameter figure was confirmed in `docs/PHASE_5A_PARAMETER_ANALYSIS.md`
and by the training-run record, whose model config is `configs/model/phase5a_5m.json`.

No checkpoint was loaded into a differently sized model during this audit. The
tokenizer artifact ID recorded in the Phase 3 checkpoint metadata is
`cbc8a2ed…`, produced by the 512-vocabulary artifact.

---

## 5. Tokenizer

- Active artifact: `configs/tokenizer/phase2_byte_level_bpe_v0_1`.
- Type: byte-level BPE, vocabulary 512.
- Eleven special tokens at IDs 0–10: `<pad>`, `<unk>`, `<bos>`, `<eos>`,
  `<system>`, `<user>`, `<assistant>`, `<tool>`, `<code>`, `</code>`, `<image>`.
- Measured compression on the 2026-11-05 sample scan: **1.34–1.75 characters per
  token**, median ≈ **1.47**. This is very low for code and means 500-character
  chunks average ≈ 310–340 tokens including special tokens.
- Consequence: with a 256-token model context, only ~3–30% of 500-character
  chunks fit depending on language, and 3,000-character chunks almost never fit.
  The expanded-corpus context filter therefore rejects most oversized samples.
  This is a measured limitation of the active tokenizer, not a data error.

The 8,192 / 16,384 / 24,576 / 32,768 comparison has been run previously only on
synthetic text, where every candidate saturated at 1,069 actual tokens. That
result is not decision-grade. The representative-corpus comparison required by
the mission is recorded separately in `docs/PRODUCTION_TOKENIZER_COMPARISON.md`
once the expanded corpus exists. **No tokenizer has been replaced.**

---

## 6. Evaluation

Fixtures: `core_v1`, 10 tasks across code completion, function generation,
explanation, debugging, refactoring, syntax correctness, unit-test generation,
instruction understanding and multi-file understanding. No generation is executed:
`unit_test_pass_rate` is `null` because no isolated sandbox exists.

| Evaluation | Checkpoint | Validation loss | Perplexity | Exact match | Prefix match | Syntax rate | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline | phase3, 495,104 params, step 2 | 5.808015 | 332.96 | 0.0% | 100% | 66.67% | No |
| Initial pretraining | phase5a, 4,935,680 params, step 420 | **4.655018** | 105.11 | **0.0%** | 20% | **11.11%** | No |

The Phase 5A model improved loss by 1.153 over the baseline but produced less
syntactically valid code (11.11% vs 66.67%) and fewer exact prefix matches. This
is consistent with a tiny model trained for one epoch on 122k tokens, and it is
not evidence of coding capability. Thresholds require syntax ≥ 80%; nothing has
passed.

---

## 7. Studio state

- Backend binds `127.0.0.1:8000` only; public binding requires an explicit
  environment override and is refused by default.
- Frontend production build is served from `/` by the backend; no separate dev
  server is required.
- Job runner: persistent jobs, staged concurrency (2 jobs, 1 clone, 2 inspections,
  2 processing), heartbeats, watchdog, restart recovery.
- Restart recovery requeues repositories left in recoverable states, reuses
  verified clones, and marks unfinished jobs interrupted. It never marks an
  interrupted job completed.
- Repositories that fail (for example because a machine sleep exceeds the stall
  timeout) remain `failed` and require an explicit retry; retries reuse a verified
  clone instead of re-downloading.

---

## 8. Historical metric verification

| Claim | Verified value | Verdict |
| --- | --- | --- |
| ~4.94M parameters | 4,935,680 (phase5a config) | Confirmed |
| ~1,050 records | 1,050 (initial corpus) | Confirmed |
| ~152.5K tokens | 152,523 | Confirmed |
| 840 / 105 / 105 split | 840 / 105 / 105 (v2, frozen) | Confirmed |
| Validation loss ~4.655 | 4.655018 on `core_v1` | Confirmed |
| Exact match 0% | 0.0% | Confirmed |
| Python syntax validity 11.1% | 11.11% | Confirmed |

The 4.94M figure belongs to the Phase 5A model, not to the 495,104-parameter
Phase 3 reference checkpoint. Both are preserved; reports must not conflate them.

---

## 9. Expanded corpus and training-preflight status

The acquisition and corpus build are complete. License screening covered 85
unique candidates (81 approved, 2 pending, 2 excluded); 54 newly selected
repositories plus 6 reused sources (60 total) were acquired, and all 60 reached
`completed` with pinned-commit and sample-count verification. Corpus
`nyxo-code-coding-corpus-v2` is `ready` (deliberately not frozen) with 196,200
records / 32,327,742 tokens and an exact 156,960 / 19,620 / 19,620 split. Split
mode is `source`: all 60 repositories sit in exactly one split, with no source
leakage. The 256-token context under the active 512-vocab tokenizer rejected
2,121,993 of 2,331,339 extracted candidates (91.0%), so the final token count is
32.3M, not the 259M pre-filter estimate.

Tokenizer comparison on a 67,322-train / 3,689-eval corpus sample measured
1.4128 chars/token for the active 512 vocabulary versus 3.1977 (8K), 3.4232
(16K), 3.5217 (24K) and 3.5760 (32K). No tokenizer was replaced; 8K is the
recommended subject of a future, separately approved experiment.

The independent preflight (`docs/preflight_validation.json`) confirmed record
counts, split integrity, unique IDs, batch shapes ≤ 256 tokens, vocab bounds and
exact tokenizer round-trip without running an optimizer step. The exact proposed
training configuration and its sole open gate (owner freeze approval) are in
`docs/TRAINING_PREFLIGHT.md`. Companion documents with the authoritative
measurements:

- `docs/REPOSITORY_DISCOVERY_REPORT.md`
- `docs/REPOSITORY_LICENSE_REGISTER.md`
- `docs/REPOSITORY_ACQUISITION_REPORT.md`
- `docs/CODING_CORPUS_QUALITY_REPORT.md`
- `docs/CODING_DATASET_V1_REPORT.md`
- `docs/REPOSITORY_SPLIT_AUDIT.md`
- `docs/PRODUCTION_TOKENIZER_COMPARISON.md`
- `docs/CODING_TRAINING_STRATEGY.md`
- `docs/TRAINING_RESOURCE_ESTIMATE.md`
- `docs/EVALUATION_BASELINE_REPORT.md`
- `docs/MASTER_INITIATIVE_COMPLETION_REPORT.md`

All listed documents carry measured values for this audit.

---

## 10. Risks and open gaps

1. **Tokenizer efficiency.** 1.47 characters/token wastes context and forces
   aggressive sample rejection at a 256-token limit. A larger vocabulary is
   likely beneficial but remains an owner decision.
2. **Context vs chunk size.** 500-character chunks average ≈330 tokens. Retention
   under a 256-token cap is roughly 10–15%; the rejection report must state this
   explicitly rather than presenting a small clean corpus as full coverage.
3. **No execution sandbox.** Unit-test pass rate cannot be measured; no untrusted
   code is executed on the host.
4. **Instruction data.** Repository acquisition cannot produce genuine
   prompt/completion pairs. Category E (instruction training) remains empty and
   must not be fabricated from source files.
5. **Copyleft exclusion.** CPython (PSF) and mypy remain unapproved; Git
   (GPL-2.0) and TheAlgorithms/JavaScript (GPL-3.0) are excluded. They are
   retained on disk for inspection but are not eligible for any dataset.
6. **Machine sleep.** The host can suspend mid-job. The watchdog correctly fails
   stalled jobs; retries reuse verified clones. Wall-clock completion time is
   therefore uncertain.
7. **Historical v1 split defect.** Dataset v1 remains "ready" with an incorrect
   split. It must not be used for training; v2 is the valid historical baseline.

---

## 11. Conclusion

The historical project state is intact and the claimed metrics are reproducible.
The 4.94M-parameter Phase 5A model remains a loss-only, non-capable pilot with
0% exact match and 11.11% syntax validity. Historical datasets, tokenizer and
checkpoints were preserved byte-for-byte. Acquisition, corpus construction,
quality/deduplication, leakage-safe splits, tokenizer measurement and the
training preflight are complete. Corpus v2 is `ready`, not frozen; production
training, dataset freezing and tokenizer replacement remain blocked pending
explicit owner approval.
