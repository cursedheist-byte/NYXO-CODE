# Dataset Split Audit Report

**Dataset:** `NYXO-CODE-INITIAL-CORPUS` (`nyxo-code-initial-corpus-v1`)
**Audit date:** 2026-11-05
**Scope:** split assignment, source/category grouping, stratification, quotas, duplicate leakage, API and UI reporting
**Status:** fixed and verified; v1 preserved, corrected v2 built, no training started

---

## 1. Executive summary

The 290 / 58 / 702 result was **not** a display bug and **not** a rounding bug. The splitter grouped every record by repository when source-level leakage prevention was enabled, then greedily assigned each whole repository to whichever split was furthest below its target ratio. With source sizes of **702, 266, 26, 25, 24, 7**, whole-source assignment made the 840 / 105 / 105 quotas mathematically impossible, and the algorithm silently accepted the distorted result.

The allocator now:

- computes exact integer quotas with largest-remainder rounding;
- keeps exact- and near-duplicate groups atomic;
- stratifies by task category while preserving the global quotas;
- applies whole-source grouping only when an exact source partition exists, otherwise falls back with an explicit recorded note;
- validates that every retained record is assigned exactly once;
- persists split provenance and audit metadata for API and UI display.

The corrected dataset `nyxo-code-initial-corpus-v2` contains **1,050 records split 840 / 105 / 105**, verified through the API, the stored artifacts, and the UI.

---

## 2. Observed failure and reproduction

### 2.1 Stored evidence (v1)

`split_assignment.json` in `studio/workspace/datasets/8b010a9db52647f1a70dd52767be3b87/`:

| Source | Records | Assigned split |
|---|---:|---|
| `rea` (`a2601bee…`) | 702 | test |
| `fastapi` (`fa929cc2…`) | 266 | train |
| `TheAlgorithms/Python` (`73163601…`) | 24 | train |
| `flask` (`18e05c96…`) | 26 | validation |
| `full-stack-fastapi-template` (`336d5b36…`) | 25 | validation |
| `itsdangerous` (`4981ce81…`) | 7 | validation |
| **Total** | **1,050** | **290 train / 58 validation / 702 test** |

The stored config was `train_ratio=0.8`, `validation_ratio=0.1`, `test_ratio=0.1`, `seed=1337`, `prevent_source_leakage=true`.

### 2.2 Reproduction through the real splitter

Loading `deduplicated.jsonl` and replaying the original `split_samples` call reproduced the stored counts exactly and produced an identical `sample_to_split` map:

```
reproduced counts: {'train': 290, 'validation': 58, 'test': 702}
stored counts:     {'test': 702, 'train': 290, 'validation': 58}
match stored: True
```

This rules out a UI-only or serialization-only explanation.

---

## 3. Root cause

### 3.1 Whole-source units make the quotas unreachable

`split_samples` built one atomic unit per repository when `prevent_source_leakage` was true:

```python
unit = f"source:{sample.source_id}" if policy.prevent_source_leakage else f"group:{dedup_group}"
```

No source partition can produce 840 / 105 / 105 from sizes `702, 266, 26, 25, 24, 7`:

- 702 only fits train;
- 266 then fits no remaining split (train would need 138; validation/test allow 105);
- after those two, the remaining sources sum to only 82 records.

The source sizes therefore force an unbalanced result. The old code never checked feasibility.

### 3.2 Greedy assignment accepts severe overshoot

The old allocator selected the split with the lowest `current / target` ratio and added the **entire** source:

```python
selected = min(eligible, key=lambda name: (current[name] / max(target[name], 1.0), ...))
current[selected] += len(unit_members[unit])
```

Order after the seeded shuffle produced:

1. 702-record source → test (target 105) → test overshoots by 597;
2. 266 + 24 → train → 290;
3. 7 + 26 + 25 → validation → 58.

### 3.3 Source leakage was forced on and never validated

`run_dataset_build` hardcoded the setting instead of reading the dataset configuration:

```python
prevent_source_leakage=len(filtered_sources) >= 3,
```

and `SplitAssignment.validate()` only checked that `sum(counts) == len(sample_to_split)`. It could not detect that the proportions were wrong, so the build completed as `ready`.

### 3.4 Display was faithful, not correct

- API serializer returned the stored database counters: `{"train": 290, "validation": 58, "test": 702}`.
- UI rendered `${splits.train}/${splits.validation}/${splits.test}` in train/validation/test order.
- Records API filtered by the stored assignment, so per-split filters matched 290 / 58 / 702.

The labels and ordering were correct. They accurately displayed an incorrect allocation. There was also no split-audit surface to reveal that targets had been missed.

---

## 4. Fixes

### 4.1 Exact largest-remainder quotas

Added `expected_split_counts(total, config)` in `src/training/data/splitting.py`. Fractional quotas are floored, and the remaining records are distributed by largest fractional remainder with a fixed `train → validation → test` tie-break. Results:

| Records | Train | Validation | Test |
|---:|---:|---:|---:|
| 10 | 8 | 1 | 1 |
| 100 | 80 | 10 | 10 |
| 1,050 | 840 | 105 | 105 |
| 1,051 | 841 | 105 | 105 |
| 13 | 11 | 1 | 1 |
| 97 | 77 | 10 | 10 |

### 4.2 Atomic duplicate groups

All exact and near-duplicate groups are built from the deduplication result and assigned as indivisible units. No member of a duplicate group can land in a different split. The assignment validates that every sample appears exactly once and that counts agree with assignments.

### 4.3 Category-stratified allocation

`_assign_exact_units` orders units deterministically from the seed, then quota-fills with category pressure as the primary score and global quota pressure as the secondary score. Category membership is derived from `task_category`, and provenance is recorded per category and per source.

For v2 this produced:

| Category | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `code_pretraining` | 418 | 52 | 52 | 522 |
| `testing_debugging` | 312 | 38 | 39 | 389 |
| `documentation` | 73 | 10 | 9 | 92 |
| `software_engineering` | 37 | 5 | 5 | 47 |

### 4.4 Source grouping is now feasibility-gated

`_source_units` merges sources that share a duplicate group, and `_goals` searches for an exact three-way partition of those units into the target counts. Consequences:

- If an exact partition exists, whole-source grouping is applied.
- If it does not, the build falls back to duplicate-group splitting so the configured ratios are preserved, and records the reason in `split_assignment.json` and the dataset statistics.
- Only an explicit `prevent_source_leakage` setting controls the preference; older datasets default to the previous multi-repository preference and are still safely gated.

For v1's source sizes the partition is impossible, so v2 records:

> Source-level leakage prevention was requested but whole sources cannot be partitioned into the exact split quotas; fell back to duplicate-group splitting so the configured ratios are preserved.

### 4.5 Provenance and audit output

`SplitAssignment` now carries `provenance` and `notes`. Dataset statistics and the API expose `split_audit`:

```json
{
  "mode": "dedup_group",
  "targets": {"train": 840, "validation": 105, "test": 105},
  "actual":  {"train": 840, "validation": 105, "test": 105},
  "exact": true,
  "source_leakage_requested": true,
  "source_leakage_applied": false,
  "duplicate_groups": 1050,
  "sources": { "...": {"train": 0, "validation": 0, "test": 0} },
  "categories": { "...": {"train": 0, "validation": 0, "test": 0} },
  "notes": ["..."]
}
```

### 4.6 Dataset build hardening

`run_dataset_build` now:

- reads `prevent_duplicate_leakage` and `prevent_source_leakage` from the persisted dataset config;
- computes the expected counts before splitting;
- rejects a split whose assignment does not cover every retained sample exactly once;
- logs split notes and quota drift;
- writes `split_audit` into `statistics.json`, which is also returned by the dataset API.

### 4.7 UI

The dataset Summary now includes a **Split audit** card showing:

- `exact quotas` or `quota drift`;
- allocation mode (`source` or `dedup_group`);
- target and actual train/validation/test counts;
- duplicate-group count;
- whether source leakage was prevented;
- any fallback note.

The existing split counts and record-filter badges were retained.

---

## 5. Files modified

| File | Change |
|---|---|
| `src/training/data/splitting.py` | Largest-remainder quotas, duplicate-unit allocation, category stratification, source feasibility search and fallback, provenance/notes, stronger validation, seed ordering. |
| `src/training/data/__init__.py` | Export `expected_split_counts`. |
| `studio/backend/app/services/dataset_service.py` | Respect configured leakage flags, validate assignment coverage, compute targets, persist split audit, log notes. |
| `studio/backend/app/api/datasets.py` | Accept optional `prevent_source_leakage` on dataset builds. |
| `studio/backend/app/api/serializers.py` | Return `split_audit` in dataset payloads. |
| `studio/frontend/src/pages/Datasets.tsx` | Split audit card and types. |
| `tests/training/test_splitting_audit.py` | New algorithm tests (counts, determinism, duplicates, source fallback, stratification, roundtrip). |
| `studio/backend/tests/test_acceptance.py` | Updated separation test for exact quotas and gated source purity; added API split-quota test. |

---

## 6. Test results

### 6.1 New split tests (`tests/training/test_splitting_audit.py`)

19 tests passed, including:

- exact counts and single assignment for 10, 100, 1,050, 1,051, 13 and 97 records;
- deterministic output for the same seed;
- different seeds producing reproducible yet distinct membership;
- exact and near duplicates never crossing splits;
- source fallback for the real 702/266/26/25/24/7 distribution with exact 840/105/105;
- source grouping applied when sizes 80/10/10 make an exact partition possible;
- category provenance proportional to configured ratios;
- immutable split roundtrip and rejection of inconsistent counts.

### 6.2 Full suites

| Suite | Result |
|---|---|
| Backend (`studio/backend/tests`) | **49 passed in 66.76 s** |
| Training (`tests/training`) | **32 passed in 6.04 s** |
| Frontend production build (`tsc --noEmit && vite build`) | **passed** (309.22 kB bundle) |

### 6.3 Independent artifact replay

Re-running the fixed splitter against v2's stored `deduplicated.jsonl` and `duplicate_report.json`:

```
offline counts  {'train': 840, 'validation': 105, 'test': 105}
stored counts   {'test': 105, 'train': 840, 'validation': 105}
mapping identical True
split_id identical True
duplicate groups crossing splits: 0
```

---

## 7. Live verification

### 7.1 Corrected dataset v2

Built through the real API from the same six approved repositories, leaving v1 untouched:

- **ID:** `924a217b5a2b44fbb17574a954f49f27`
- **Label:** `nyxo-code-initial-corpus-v2`
- **Status:** `ready` (not frozen)
- **Records:** 1,050
- **Tokens:** 152,523
- **Splits:** **840 / 105 / 105**
- **Targets:** 840 / 105 / 105
- **Audit:** `exact: true`, `mode: dedup_group`, expected fallback note

API record filters returned exactly:

```
train       840
validation  105
test        105
```

Every returned record carried the matching split label; the union contained 1,050 unique sample IDs.

### 7.2 UI verification

The Datasets page shows:

- v2: `1,050` records, splits `840/105/105`;
- v1: `1,050` records, splits `290/58/702` (preserved as the audit reference);
- v2 Summary: `TRAIN / VAL / TEST 840/105/105`;
- **Split audit: “exact quotas”, mode `dedup_group`, targets and actual 840/105/105**, duplicate groups 1,050, source leakage prevented: no, plus the fallback note;
- Records tab: 1,050 total with correct `train`, `validation`, and `test` badges.

### 7.3 Preservation checks

| Item | State |
|---|---|
| `nyxo-code-initial-corpus-v1` | Unchanged: `ready`, 1,050 records, 290/58/702, hash `40dcbbc6c4…` |
| `e2e-dataset-v1` | Unchanged and still `frozen` (11 records, 4/3/4) |
| Checkpoints | 3, unchanged |
| Training runs | 1 existing run, unchanged |
| New training | None started |
| Model weights / architecture / tokenizer | Not modified |
| Active jobs after audit | 0 active, 0 queued |

---

## 8. Remaining limitations

1. **Source purity is best-effort.** Exact ratios are mandatory; when whole sources cannot be partitioned into the quotas, repository provenance is split across sets and the audit records a fallback note. The acceptance fixture (sources of 1, 8 and 3 records targeting 10/1/1) is such a case.
2. **Atomic duplicate groups can cause small quota drift.** If a duplicate group is larger than the remaining quota, counts may differ from the largest-remainder targets by up to one group size. The audit marks this as `quota drift`; v2 has 1,050 singleton groups and is exact.
3. **v1 is intentionally not rewritten.** It remains as evidence of the original defect. v2 is the corrected build and is not frozen; training must wait for owner approval and a frozen dataset.
4. **Category stratification balances proportions, not exact per-category margins.** Global counts are exact; category totals preserve every record and closely follow 80/10/10 (see table above).

---

## 9. Restart and use

Backend (from the project root):

```bash
cd studio/backend
../../.venv/Scripts/python.exe run.py
```

Frontend:

```bash
cd studio/frontend
npm run dev
```

Open the Datasets page and review `nyxo-code-initial-corpus-v2`. Freeze it only with an owner approval reference when the owner is satisfied; no training was started by this audit.
