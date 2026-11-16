# Master Initiative Completion Report

**Date:** 2026-11-05
**Scope:** Repository acquisition, licence screening, coding corpus, leakage-safe
splits, tokenizer comparison, resource measurement, and training preflight for
NYXO-CODE.
**Final state:** All authorized work complete. The mission initially stopped at
the training preflight; the owner then explicitly approved freezing corpus v2 and
the exact configuration. Run `3e00f898b6fe4b3e9aa46aace844bb68` completed on
2026-11-05 after 4,905 updates (12m23s) with train loss 2.7177 and validation
loss 2.98196. No checkpoint was promoted.

## 1. Final status — twelve required items

### 1. Is Studio running?

Yes. The FastAPI backend is listening only on `127.0.0.1:8000`; `/api/health`
returns `200` and the built frontend is served at `/`. It is a single process,
not a duplicate.

### 2. Which services were restarted?

The existing backend was restarted from the project virtual environment after
the host shutdown. The built frontend under `studio/frontend/dist` is served by
that backend. No duplicate server, no new port, and no development server was
started.

### 3. Which jobs were recovered?

- The five repositories interrupted in batch 2 were requeued; verified clones
  were reused.
- TypeScript and rea stalled later and were marked `failed` by the watchdog,
  then explicitly retried from their verified clones: TypeScript completed with
  236,227 samples; rea with 143,045.
- The accidental duplicate corpus build was cancelled; the completed v2 build
  was retained.
- The queue is drained. No interrupted job was marked complete without a
  verified output.

### 4. How many repositories were discovered?

85 unique candidates: 30 owner-named and 55 discovered.

### 5. How many were licence-verified?

- 81 approved on the permissive allowlist.
- 2 pending manual review: CPython (PSF) and mypy (MIT + PSF).
- 2 excluded: Git (GPL-2.0) and TheAlgorithms/JavaScript (GPL-3.0).
- `build-your-own-x` additionally excluded because no licence file exists at the
  pinned commit.
- ripgrep was manually approved after the detector failed; the Unlicense and MIT
  evidence is recorded in `docs/REPOSITORY_LICENSE_REGISTER.md` with
  `license_auto=false`.

### 6. How many were completely downloaded?

60/60 selected repositories (54 new + 6 reused) reached `completed`. All 61
completed remote clones (60 selected plus the excluded `build-your-own-x`) were
re-verified: `.git` present, HEAD equals the pinned commit, clean tree. Sample
counts were read from each repository's `samples.jsonl`.

### 7. How many are incomplete?

Zero of the 60 selected repositories. CPython remains in `licence_review` and is
not part of the corpus. Hello-World is rejected. Approved-but-unselected
repositories were intentionally deferred.

### 8. Dataset record and token counts

`nyxo-code-coding-corpus-v2` (`9510e2bbd569455f800192021b8b498e`), status
`ready` (not frozen):

| Split | Records | Tokens |
| --- | ---: | ---: |
| Train | 156,960 | 26,153,642 |
| Validation | 19,620 | 3,081,230 |
| Test | 19,620 | 3,092,870 |
| **Total** | **196,200** | **32,327,742** |

- Split mode `source`; 60 repositories each in exactly one split
  (24 train / 18 validation / 18 test); zero sources shared across splits.
- Exact 80/10/10 quotas; no empty intersections; full coverage.
- 2,331,339 extracted candidates → 2,121,993 rejected for exceeding the
  256-token context (91.0%) → 209,346 passing → 13,146 duplicates removed →
  196,200 retained. The arithmetic is reconciled in
  `docs/CODING_CORPUS_QUALITY_REPORT.md`.
- Composition: testing/debugging 78,281; code pretraining 60,195; documentation
  49,783; software engineering 7,941; instruction 0.
- Zero evaluation-fixture contamination.
- Independent read-only validation passed with **zero optimizer steps**:
  records/splits match, IDs unique, batches ≤ 237 tokens, tokenizer round-trip
  20/20, vocab bounds respected (`docs/preflight_validation.json`).

### 9. Tokenizer experiment status

Complete on a 67,322-train / 3,689-eval corpus sample (`docs/PRODUCTION_TOKENIZER_COMPARISON.md`):

| Vocabulary | Chars/token | Compression vs 512 | ≤256 tokens | Unknown | Round-trip |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 active | 1.4128 | 1.000× | — | 0 | 100% |
| 8,192 | 3.1977 | 2.263× | 98.6% | 0 | 100% |
| 16,384 | 3.4232 | 2.423× | 99.0% | 0 | 100% |
| 24,576 | 3.5217 | 2.493× | 99.3% | 0 | 100% |
| 32,768 | 3.5760 | 2.531× | 99.4% | 0 | 100% |

Matching-architecture parameter totals: 4,935,680; 6,901,760; 8,998,912;
11,096,064; 13,193,216. Hinglish and Devanagari fixture metrics were also
recorded with no round-trip or unknown-token failures. **No production tokenizer
was replaced and the active artifact is unchanged.** Isolated research candidates
(including `vocab_8192`) exist under
`studio/workspace/tokenizer_research/candidates/` for measurement only; 8K is
the strongest future candidate, subject to separate approval.

### 10. Remaining work

1. Owner approval to freeze corpus v2.
2. Owner approval of the exact preflight configuration and hash.
3. If approved: one training run, then validation/test loss, the synthetic
   baseline and non-executing Python syntax evaluation.
4. Optional later work: 8K tokenizer experiment, larger model, instruction data,
   and an isolated execution sandbox for test-pass evaluation.

### 11. Blockers

- **Dataset freeze is the only technical preflight blocker.** Studio correctly
  returns `ready: false` with: “Dataset nyxo-code-coding-corpus-v2 is 'ready';
  training requires a frozen dataset.”
- No owner approval has been recorded for training.
- 91.0% of extracted content was lost to the 256-token context limit under the
  512 tokenizer; the run sees 32.3M tokens.
- No genuine instruction/response pairs; category E is empty.
- No isolated execution sandbox, so test-pass rate remains unmeasured and
  generated code is never executed.
- Host sleep can interrupt long jobs; watchdog recovery is verified but
  wall-clock time is uncertain.

### 12. Is the preflight ready?

The configuration is **technically ready** and independently validated; it is
**not authorized to run**. Studio's read-only preflight accepted every field,
computed 4,935,680 parameters, 9,810 batches and 4,905 updates, confirmed the
hardware safety gate, and reported only the frozen-dataset error.

- Preflight document: `docs/TRAINING_PREFLIGHT.md`
- Studio response: `docs/training_preflight_result.json`
- Config hash: `e7ff3d1c1d35d08a8e6a91758a7a088a31c0e21c6f63b92ff5fc5b5ba64f441a`
- Dataset hash: `7a9d53f2672c18c3063bb61e8bb5fea044f843ea5eedcc23d1a8e5249382e865`
- Manifest hash: `7049eed07c6fdc379b75c05527f9bae556691d2b723ea4ef5303160cd9f7677f`
- Split ID: `16da5d8546f0b37ce62f`

Proposed run: `phase6-corpus-v2-5m-1ep`, unchanged 4,935,680-parameter model,
unchanged 512 tokenizer, 1 epoch, batch 16, accumulation 2, LR 3e-4, warmup 200,
linear decay, FP32, checkpoints every 250 updates. Measured batch-16
forward/backward 0.0468 s and 744 MB; estimated 10–20 minutes.

## 2. Deliverables

| Requirement | Document |
| --- | --- |
| Project/data/checkpoint audit | `docs/MASTER_DATA_AND_TRAINING_AUDIT.md` |
| Repository discovery | `docs/REPOSITORY_DISCOVERY_REPORT.md` |
| Licence register | `docs/REPOSITORY_LICENSE_REGISTER.md` |
| Acquisition report | `docs/REPOSITORY_ACQUISITION_REPORT.md` |
| Corpus quality and rejection accounting | `docs/CODING_CORPUS_QUALITY_REPORT.md` |
| Dataset history and V1/V2 counts | `docs/CODING_DATASET_V1_REPORT.md` |
| Split audit | `docs/REPOSITORY_SPLIT_AUDIT.md` |
| Tokenizer comparison | `docs/PRODUCTION_TOKENIZER_COMPARISON.md` |
| Training strategy | `docs/CODING_TRAINING_STRATEGY.md` |
| Resource estimate | `docs/TRAINING_RESOURCE_ESTIMATE.md` |
| Evaluation baseline | `docs/EVALUATION_BASELINE_REPORT.md` |
| Training preflight | `docs/TRAINING_PREFLIGHT.md` |
| Recovery report | `docs/INTERRUPTION_RECOVERY_REPORT.md` |
| Project status / decision log | `docs/PROJECT_STATUS.md`, `docs/DECISION_LOG.md` |
| Validation evidence | `docs/preflight_validation.json`, `docs/training_preflight_result.json`, `docs/training_benchmark_vocab512.json`, `docs/training_benchmark_vocab8192.json` |

## 3. Preservation and safety

- Historical datasets `88ad4cc0…` (E2E frozen), `8b010a9d…` (V1 ready), and
  `924a217b…` (V1 frozen) are intact.
- Phase 3 reference and Phase 5A checkpoints are intact; no checkpoint was
  deleted, promoted, or rewritten.
- The active 512 tokenizer artifact is unchanged.
- No production training was started; no pretrained weights were used.
- No licence was auto-approved; no copyleft repository entered the corpus.
- No repository setup script, package install, or imported test suite was run.
- Studio remains loopback-only and no secrets or credentials were logged.

## 4. Honest limitations

Corpus v2 is 32.3M tokens, not 259M, because the unchanged 256-token context
rejects 91% of extracted candidates. One epoch is ≈5.3 tokens/parameter, far
below compute-optimal. The model is a 4.94M-parameter pilot; no run on corpus v2
exists yet, so no capability claim is possible. Language imbalance and heuristic
category labels remain. Evaluation is limited to loss, exact match and syntax;
test-pass is not measurable without a sandbox. The dataset is not frozen, and
no result may be represented as a production model.

## 5. Decision requested

Approve, in two explicit steps:

1. Freezing `nyxo-code-coding-corpus-v2` with an owner reference.
2. The exact training configuration and hash in `docs/TRAINING_PREFLIGHT.md`.

Until then, no freeze and no training will be performed.
