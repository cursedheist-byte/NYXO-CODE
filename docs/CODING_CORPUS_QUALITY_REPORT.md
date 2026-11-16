# Coding Corpus Quality Report

**Project:** NYXO-CODE
**Corpus dataset:** `nyxo-code-coding-corpus-v2`
**Dataset ID:** `9510e2bbd569455f800192021b8b498e`
**Build date:** 2026-11-05
**Status:** ready (not frozen; awaiting owner review)

---

## 1. Input and accounting

The corpus was built from the 60 completed, license-approved, non-excluded
remote repositories selected by the mission. All 60 clones were verified at
their pinned commits before the build and all 2,331,339 sample lines matched the
Studio counters.

| Stage | Records | Notes |
| --- | ---: | --- |
| Raw extracted samples | 2,331,339 | 500-character chunks from the 60 repositories |
| Rejected as `exceeds_context` | 2,121,993 | 91.0% of raw; token length > 256 |
| Passed context/language/category filters | 209,346 | 9.0% of raw |
| Removed by exact/near deduplication | 13,146 | 6.3% of context-passing records |
| **Retained for the dataset** | **196,200** | 8.4% of raw samples |

The accounting is exact: 2,121,993 + 13,146 + 196,200 = 2,331,339.

The dominant rejection reason is the active tokenizer. With a 512-token
vocabulary averaging 1.41 characters/token, a 500-character chunk typically
encodes to 300–360 tokens, which cannot fit the model's 256-token context.
Only 9.7% of evaluation chunks fit 256 tokens under the active tokenizer; with
an 8,192+ vocabulary that rises above 98% (see
`docs/PRODUCTION_TOKENIZER_COMPARISON.md`).

## 2. Composition of the retained corpus

### 2.1 Category

| Category | Records | Share |
| --- | ---: | ---: |
| testing_debugging | 78,281 | 39.9% |
| code_pretraining | 60,195 | 30.7% |
| documentation | 49,783 | 25.4% |
| software_engineering | 7,941 | 4.0% |
| instruction_training | 0 | 0.0% |

`instruction_training` is empty because no genuine, approved prompt/completion
pairs exist in the selected repositories. No synthetic instruction pairs were
created; fabricating them would violate the mission constraints.

### 2.2 Content type

| Content type | Records |
| --- | ---: |
| test | 78,281 |
| source | 60,195 |
| documentation | 49,783 |
| config | 3,919 |
| manifest | 3,243 |
| build | 766 |
| api_definition | 13 |

### 2.3 Language

| Language | Records | Share |
| --- | ---: | ---: |
| typescript | 63,685 | 32.5% |
| javascript | 33,122 | 16.9% |
| markdown | 33,253 | 16.9% |
| text | 12,660 | 6.5% |
| python | 10,275 | 5.2% |
| rust | 8,508 | 4.3% |
| json | 7,992 | 4.1% |
| go | 6,256 | 3.2% |
| svelte | 3,497 | 1.8% |
| html | 1,679 | 0.9% |
| yaml | 1,695 | 0.9% |
| cpp | 1,328 | 0.7% |
| css | 1,256 | 0.6% |
| unknown | 7,955 | 4.1% |
| other (32 languages) | 4,116 | 2.1% |

### 2.4 Tokens and sequence length

| Measure | Value |
| --- | ---: |
| Total tokens (tokenizer-measured) | **32,327,742** |
| Mean sequence length | 164.77 |
| Median | 177 |
| p90 | 247 |
| p99 | 256 |
| Maximum | 256 |
| Context limit | 256 |

## 3. Deduplication

| Measure | Value |
| --- | ---: |
| Cross-source candidate pairs (MinHash bands, capped at 200,000) | 3,351 |
| Exact duplicate groups | 6,042 |
| Near-duplicate pairs above threshold 0.9 | 3,351 |
| Samples excluded by exact/near dedup | 13,146 |

Every duplicate group is atomic in the split assignment, so a duplicate or
near-duplicate group cannot cross train/validation/test. Exact duplicates are
compared by SHA-256 of the full sample text; near duplicates use MinHash band
candidates and a bounded similarity comparison.

## 4. Source distribution and concentration

The corpus has 60 sources. The largest contributors after context filtering are:

| Repository | Records | Share of corpus |
| --- | ---: | ---: |
| TypeScript | 37,365 | 19.0% |
| vscode | 28,632 | 14.6% |
| next.js | 23,627 | 12.0% |
| prisma | 19,060 | 9.7% |
| node | 10,662 | 5.4% |
| ruff | 10,040 | 5.1% |
| pnpm | 7,839 | 4.0% |
| rea | 7,676 | 3.9% |
| svelte | 6,547 | 3.3% |
| react | 5,600 | 2.9% |

The top five sources supply 60.7% of retained records. This concentration is a
direct result of import size and context filtering, not of deliberate
weighting. Any training mixture must account for it (for example by sampling
caps), and conclusions about low-resource languages must be avoided.

## 5. Quality controls applied

- UTF-8 validation; invalid UTF-8 samples rejected (`ingestion:invalid_utf8` 55).
- Exact and near duplicate removal (13,146 samples).
- Secret detection rejected 284 samples at ingestion; sensitive filenames
  rejected 449.
- Generated code (1,754), generated lockfiles (177), minified code (811),
  oversized files (5), too-small files (6,029), and line-too-long files (473)
  were rejected at ingestion.
- Excluded directories (54,576) and unsupported or excluded file types
  (37,906) were rejected before extraction.
- Evaluation fixtures are hashed and any matching sample is rejected as
  `evaluation_contamination` (0 matches in this build).
- Every sample carries repository ID, pinned commit, path, language, category,
  content type and token count through the manifest.
- The manifest has 60 sources, all marked approved; license records are
  permissive (MIT, Apache-2.0, BSD-2/3-Clause, Unlicense/MIT for ripgrep).

## 6. Limitations

1. **No instruction data.** Category E is empty; Stage 3 instruction tuning is
   not supported by this corpus.
2. **No execution-based quality signal.** Test files are classified by path and
   content heuristics; they were not executed, and test-pass quality is not
   measured.
3. **Language imbalance.** TypeScript/JavaScript/markdown dominate; Python is
   5.2%, Rust 4.3% and Go 3.2%. C/C++/Java are marginal.
4. **Tokenizer-driven loss.** 91% of extracted samples were rejected for
   context length. This is a tokenizer limitation, not a data defect, and is the
   strongest argument for a larger vocabulary.
5. **Classification is heuristic.** Category and language labels come from path
   and content rules, not from a validated classifier; `unknown` remains 4.1%.
6. **Repository-level split effects.** Strict whole-repository isolation makes
   category and language proportions differ between splits; see
   `docs/REPOSITORY_SPLIT_AUDIT.md`.
7. **No human quality review.** Quality gates are automated; no manual code
   review was performed.

## 7. Artifacts

All artifacts are under
`studio/workspace/datasets/9510e2bbd569455f800192021b8b498e/`:

| Artifact | Size | SHA-256 prefix |
| --- | ---: | --- |
| `manifest.json` | 69,371 B | `cd67233954e10835` |
| `split_assignment.json` | 21,557,132 B | `6d870aa9c09cb3d7` |
| `statistics.json` | 31,058 B | `7ab98fb0bf930a54` |
| `deduplicated.jsonl` | 443,128,942 B | `897fbd883bfcc7d1` |
| `duplicate_report.json` | 36,565,375 B | `515d24a93d110754` |
| `rejection_report.json` | 601,154,143 B | `754bb35689e8f3f1` |
| `license_manifest.json` | 67,205 B | `47c86d3abcba097e` |

Total dataset directory size: 2,267 MiB.

The dataset is **not frozen**. Freezing, training use and any checkpoint
comparison remain owner decisions.
