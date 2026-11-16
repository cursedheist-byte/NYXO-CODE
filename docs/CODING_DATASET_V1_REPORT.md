# Coding Dataset V1 Report

**Project:** NYXO-CODE
**Report date:** 2026-11-05
**Scope:** the original `NYXO-CODE-INITIAL-CORPUS` datasets (versions 1 and 2)
and the small end-to-end fixture dataset. This report does not describe the
expanded repository corpus, which is reported in
`docs/CODING_CORPUS_QUALITY_REPORT.md` and `docs/REPOSITORY_SPLIT_AUDIT.md`.

---

## 1. Preserved datasets

| Dataset | Version | Status | Records | Train | Validation | Test | Tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| E2E Dataset | 1 | frozen | 11 | 4 | 3 | 4 | 1,721 |
| NYXO-CODE-INITIAL-CORPUS | 1 | ready, superseded | 1,050 | 290 | 58 | 702 | 152,523 |
| NYXO-CODE-INITIAL-CORPUS | 2 | frozen | 1,050 | 840 | 105 | 105 | 152,523 |

Dataset identifiers:

- E2E: `88ad4cc0f843452a901b2fe66cf3b90a`
- V1: `8b010a9db52647f1a70dd52767be3b87`
- V2: `924a217b5a2b44fbb17574a954f49f27`

All three remain on disk. Version 1 was not deleted or overwritten after V2 was
built; it is retained as the evidence of the split defect described in §3.

---

## 2. Composition (V1 and V2 share the same samples)

| Category | Records |
| --- | ---: |
| code_pretraining | 522 |
| testing_debugging | 389 |
| documentation | 92 |
| software_engineering | 47 |
| instruction_training | 0 |

| Language | Records |
| --- | ---: |
| typescript | 537 |
| python | 237 |
| markdown | 73 |
| javascript | 56 |
| text | 34 |
| json | 24 |
| yaml | 19 |
| shell | 17 |
| unknown | 15 |
| rst | 8 |
| c | 7 |
| assembly | 6 |
| html | 6 |
| java | 5 |
| config | 3 |
| batch | 1 |
| swift | 1 |
| xml | 1 |

Sources: six repositories (itsdangerous 7, TheAlgorithms/Python 24, fastapi 267,
rea 704, plus two more). `rea` alone supplied 67% of records. This concentration
is why V1/V2 are a pipeline fixture, not a representative coding corpus.

Deduplication removed 7 samples across 5 exact groups; two cross-source
candidate pairs were examined and two near-duplicate pairs were retained in the
decision record. Context filtering rejected **23,907** samples as
`exceeds_context` because 3,000-character chunks could not fit the 256-token
context under the 512-vocabulary tokenizer. This rejection count is the main
reason the historical corpus is small.

Token statistics for both versions: 152,523 total tokens (122,133 train,
15,394 validation, 14,996 test); mean length 145.26 tokens, p50 148, p90 235,
p99 254, maximum 256.

---

## 3. Version 1 split defect

Version 1 assigned quotas at the per-group level instead of filling global
quotas with atomic duplicate groups. The resulting split was:

- train 290 (27.6%)
- validation 58 (5.5%)
- test 702 (66.9%)

A test split holding two thirds of the data is not a usable training/evaluation
partition. Version 1 is preserved for audit but must never be used for a
training run or a capability comparison.

Version 2 uses the corrected duplicate-aware largest-remainder splitter and
records exactly 840 / 105 / 105 (80% / 10% / 10%). Coverage was validated: each
retained sample maps to exactly one split and the build fails otherwise.

---

## 4. Version 2 leakage status

The build requested both duplicate-group and whole-source leakage prevention.
The recorded split provenance shows:

- `mode = "dedup_group"`
- `source_leakage_requested = true`
- `source_leakage_applied = false`
- note: *“Source-level leakage prevention was requested but whole sources cannot
  be partitioned into the exact split quotas; fell back to duplicate-group
  splitting so the configured ratios are preserved.”*

Therefore every repository in V1/V2 contributes samples to all three splits.
The duplicate-group atomicity prevents the same or near-identical sample from
crossing splits, but it does **not** satisfy the mission's repository-level
leakage-safe requirement. That failure is recorded here and must not be repeated
in the expanded corpus, where `require_source_isolation=true` is enforced.

---

## 5. Provenance and approvals

- Owner approval reference on V1/V2: `nyxo-owner-approval-2026-11-05-01`.
- License records: BSD-3-Clause and MIT, both permissive and approved.
- Every source record carries repository ID, pinned commit, acquisition time,
  content hash and preprocessing version.
- V2 is frozen; any expanded corpus must be a new dataset version.

Artifact hashes recorded for V2:

| Artifact | SHA-256 prefix |
| --- | --- |
| `split_assignment.json` | `13f615abca6d84d8` |
| `deduplicated.jsonl` | `ff54ed0aef50a3ee` |
| `manifest.json` | `13c5d5923f220b13` |
| `statistics.json` | `56b97bbdd691090b` |

---

## 6. Suitability and decision

V2 is suitable only as a pipeline and split regression fixture. With 1,050
records, six sources, 67% concentration in one source, no instruction pairs and
a tokenizer that forces most repository text to be rejected, it cannot support
coding pretraining or capability claims.

**Decision:** preserve V1 and V2 unchanged; do not train on V1; treat V2 as a
fixture. Use the expanded, repository-isolated corpus for any future coding
training, subject to owner approval and the tokenizer decision.
