# Repository Split Audit

**Project:** NYXO-CODE
**Audit date:** 2026-11-05
**Datasets audited:** `nyxo-code-initial-corpus-v1` (historical),
`nyxo-code-initial-corpus-v2` (frozen), `nyxo-code-coding-corpus-v2` (new)

---

## 1. Requirement

The mission requires repository-level leakage-safe splits:

- every sample of one repository must stay in the same split;
- related source files and duplicate groups must not be distributed across
  splits;
- split coverage must be complete and non-overlapping;
- actual counts must be reported, not assumed.

## 2. Historical datasets

### 2.1 Version 1 defect

`nyxo-code-initial-corpus-v1` allocated quotas per duplicate group instead of
filling global quotas with atomic groups. Result: **290 train / 58 validation /
702 test** for 1,050 records. A 67% test split is unusable. V1 is preserved but
must not be trained on.

### 2.2 Version 2 correction

`nyxo-code-initial-corpus-v2` uses the corrected largest-remainder splitter and
records exactly **840 / 105 / 105**. Coverage is complete.

However, the split provenance records:

- `mode = "dedup_group"`
- `source_leakage_requested = true`
- `source_leakage_applied = false`
- note: whole sources could not be partitioned into the exact quotas, so the
  build fell back to duplicate-group splitting.

Therefore V2 keeps duplicate groups atomic but **does not** keep each repository
in a single split. Every one of its six sources contributes to all three splits.
This is the exact limitation the mission asked to avoid in the expanded corpus.

## 3. New expanded corpus

### 3.1 Method

`split_samples(..., SplitConfig(train_ratio=0.8, validation_ratio=0.1,
test_ratio=0.1, seed=1337, prevent_duplicate_leakage=True,
prevent_source_leakage=True, require_source_isolation=True), ...)` was used.

Source units are whole repositories after deduplication-aware grouping. The
splitter computes largest-remainder targets, then searches for a subset of
whole-source units that hits the exact quotas. If an exact subset cannot be
found, `require_source_isolation=true` forces the whole-repository greedy
fallback instead of silently reverting to duplicate-group splitting.

### 3.2 Result

| Split | Records | Tokens | Sources |
| --- | ---: | ---: | ---: |
| Train | 156,960 | 26,153,642 | 24 |
| Validation | 19,620 | 3,081,230 | 18 |
| Test | 19,620 | 3,092,870 | 18 |
| **Total** | **196,200** | **32,327,742** | **60** |

- Counts hit 80.0% / 10.0% / 10.0% exactly.
- Token shares are 80.9% / 9.5% / 9.6%.
- Provenance records `mode = "source"` and
  `source_leakage_applied = true`.
- **0 sources appear in more than one split.**
- Pairwise source-set intersections are empty for train/validation, train/test
  and validation/test.
- `sample_to_split` covers all 196,200 retained samples exactly once; the build
  fails if coverage is not exact.
- Duplicate groups are atomic and stay within one source unit, so they cannot
  cross splits either.

### 3.3 Category distribution by split

| Category | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| code_pretraining | 51,095 (32.6%) | 3,715 (18.9%) | 5,385 (27.4%) |
| testing_debugging | 61,690 (39.3%) | 10,807 (55.1%) | 5,784 (29.5%) |
| documentation | 38,074 (24.3%) | 4,596 (23.4%) | 7,113 (36.2%) |
| software_engineering | 6,101 (3.9%) | 502 (2.6%) | 1,338 (6.8%) |

Source isolation necessarily prevents category-stratified quotas. The
validation split is deliberately Python/Svelte/fastapi/pydantic-heavy and 55%
test files; the test split is documentation-heavy. This is a real property of
the assignment, not a bug, but it means per-category validation loss must be
interpreted with the category counts above.

### 3.4 Language distribution by split (top entries)

| Split | Top languages |
| --- | --- |
| Train | typescript 59,172 (37.7%), javascript 26,409 (16.8%), markdown 23,204 (14.8%), text 12,146, rust 7,366, unknown 7,197, json 6,581, go 4,778 |
| Validation | python 5,415 (27.6%), markdown 3,955 (20.2%), svelte 3,492 (17.8%), javascript 2,167, cpp 943, rust 845, go 838 |
| Test | markdown 6,094 (31.1%), javascript 4,546 (23.2%), typescript 4,438 (22.6%), json 966, go 640, python 466 |

### 3.5 Source concentration by split

| Split | Largest source | Share | Second | Third |
| --- | --- | ---: | --- | --- |
| Train | TypeScript 37,365 | 23.8% | vscode 28,632 (18.2%) | next.js 23,627 (15.1%) |
| Validation | svelte 6,547 | 33.4% | fastapi 2,965 (15.1%) | pydantic 2,702 (13.8%) |
| Test | react 5,600 | 28.5% | vitest 3,063 (15.6%) | jest 2,706 (13.8%) |

No split contains a repository outside its own assigned source set.

## 4. Verification performed

1. Recomputed split counts from `split_assignment.json`: 156,960 / 19,620 /
   19,620.
2. Recomputed token totals from `deduplicated.jsonl`: 26,153,642 / 3,081,230 /
   3,092,870.
3. Checked the source-to-split provenance map: 60 sources, 0 assigned to more
   than one split, 0 pairwise intersections.
4. Checked coverage: 196,200 unique sample IDs, matching the dataset record
   count.
5. Ran the split test suite: **25 passed, 72 deselected** (16.53 s), covering
   exact quotas, atomic groups, uneven sizes and source isolation.

## 5. Comparison summary

| Property | V1 | V2 (historical) | New coding corpus v2 |
| --- | --- | --- | --- |
| Counts | 290/58/702 | 840/105/105 | 156,960/19,620/19,620 |
| Exact ratios | No | Yes | Yes |
| Duplicate groups atomic | No | Yes | Yes |
| Source-level isolation | No | **No (fell back)** | **Yes** |
| Category stratification | Partial | Yes | No (source-driven) |
| Coverage verified | No | Yes | Yes |

## 6. Decision

The new expanded corpus satisfies the repository-level leakage-safe
requirement. Its split is accepted for the training preflight, subject to owner
approval of the dataset and tokenizer. The historical V2 limitation is recorded
and must not be described as source-isolated.
