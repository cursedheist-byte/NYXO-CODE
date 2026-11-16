# Dataset Versioning Specification

**Implementation:** `studio/backend/app/services/dataset_service.py`,
`api/datasets.py`  
**Verified by:** `test_dataset_creation`, `test_dataset_versioning`,
`test_dataset_provenance`, `test_train_val_test_separation`,
`test_dataset_category_allowlist` in
`studio/backend/tests/test_acceptance.py`

## 1. Categories

A dataset may include:

- `code_pretraining`
- `documentation`
- `testing_debugging`
- `software_engineering`
- `instruction_training`

The UI offers all five. Unknown categories are rejected with HTTP 400
(`Unknown dataset categories: …`). `instruction_training` is only populated
when the imported source already carries that task category; the Studio does
not synthesise instruction/response pairs. Synthetic instruction generation
would be a separate, explicitly approved step and is not implemented.

## 2. Build request

`POST /api/datasets`:

```json
{
  "name": "Training Corpus v1",
  "repository_ids": ["..."],
  "languages": [],
  "categories": ["code_pretraining", "documentation"],
  "train_ratio": 0.9,
  "validation_ratio": 0.05,
  "test_ratio": 0.05,
  "seed": 1337,
  "max_sample_tokens": 256,
  "near_duplicate_threshold": 0.9,
  "exclude_exact_duplicates": true,
  "exclude_near_duplicates": true,
  "owner_approval_reference": "owner-2026-11-04-dataset-1",
  "notes": "..."
}
```

Preconditions:

- an owner approval reference is required;
- at least one repository;
- every repository must be non-excluded, status `completed`, licence
  `approved`, and have an existing sample file inside the workspace.

## 3. Versioning

Versions are scoped per dataset name:

1. `version = max(existing version for this name) + 1`.
2. `label = "<slug>-v<version>"`, unique across the database.
3. A new row is created for every build. Existing datasets are never mutated
   into a new version.
4. The version and label are written into the manifest (`dataset_version`),
   `dataset.json`, and the database.

`GET /api/datasets/compare?first=<id>&second=<id>` returns record/token deltas,
split counts, language/category distributions, and duplicate statistics without
modifying either dataset.

## 4. Build pipeline

1. **Filter sources** — language, category, non-empty text, evaluation-fixture
   contamination, context length, and total-sample cap; rejections recorded.
2. **Provenance manifest** — Phase 4 `DatasetManifest` with licence records and
   source records; validated and source-verified.
3. **Combine** selected samples into `raw/combined.jsonl`.
4. **Phase 4 preprocessing** — `preprocess_jsonl` validates against the manifest
   and writes `processed_all.jsonl` and `preprocessing_report.json`.
5. **Deduplication** — cross-source exact/near duplicates via Phase 4
   `deduplicate_samples`; writes `duplicate_report.json` and
   `deduplicated.jsonl`.
6. **Split** — Phase 4 `split_samples` with duplicate leakage prevention and,
   when at least three sources are included, source-level leakage prevention.
   `split_assignment.json` is saved immutably.
7. **Statistics** — record/token counts, per-split counts and tokens, language,
   category and content-type distributions, token-length percentiles,
   per-source tokens, duplicate counts, rejection counts, licence manifest,
   source repositories, and build timestamp.
8. **Content hash** — SHA-256 over the canonical manifest, the processed JSONL
   file hash, the canonical split, and licence records.
9. **Finalise** — status `ready`, artifact paths, counts, max sample tokens,
   statistics, licence manifest, and content hash written to the row.

Failure at any step sets status `failed` with the error text and an event log;
partial artifacts remain in the dataset directory for inspection. A cancelled
build is marked failed with “Build cancelled by owner”.

## 5. Splits and leakage

- Ratios must be positive and sum appropriately; the request is validated by
  the API/Phase 4 config.
- `prevent_duplicate_leakage=True` keeps exact and near-duplicate groups in one
  split.
- `prevent_source_leakage` is enabled when the number of included sources is at
  least three, so a repository's samples do not appear in multiple splits.
  With fewer than three sources it is disabled and a warning event is recorded.
- The split has a stable `split_id` and references the manifest ID/version;
  training preflight refuses a split that does not match the manifest.

## 6. Freeze

`POST /api/datasets/{id}/freeze` with an owner reference:

- only `ready` datasets can be frozen;
- an already-frozen dataset is returned unchanged;
- freezing records `frozen_at`, writes an `Approval` row, and logs the event;
- training requires `status == "frozen"` when
  `training.require_frozen_dataset` is true (default).

Freezing does not start training and does not select a checkpoint.

## 7. Artifacts

```
datasets/{dataset_id}/
├── manifest.json
├── license_manifest.json
├── raw/combined.jsonl
├── processed_all.jsonl
├── deduplicated.jsonl
├── split_assignment.json
├── preprocessing_report.json
├── duplicate_report.json
├── rejection_report.json
├── statistics.json
└── dataset.json
```

`GET /api/datasets/{id}/records?split=` pages through processed records;
`GET /api/datasets/{id}/rejections` returns dataset-level and ingestion-level
rejection evidence; `GET /api/datasets/{id}/export` builds a ZIP inside the
workspace and returns it.

## 8. Statuses

| Status | Meaning |
| --- | --- |
| `queued` | Record created, job queued. |
| `building` | Pipeline running. |
| `ready` | Built, awaiting owner freeze. |
| `frozen` | Owner-approved immutable dataset for training. |
| `failed` | Build error/cancellation; error recorded. |

Downloads/exports are refused when there are no artifacts.

## 9. Verified evidence

The acceptance suite builds datasets from local fixtures and verifies:

- a build completes with non-zero records/tokens and all three splits;
- source repositories and licence manifest entries are present;
- exact-duplicate statistics are non-zero for the duplicated fixture content;
- a second build with the same name increments version and changes
  label/content hash;
- every dataset record has source URL, licence, and repository ID;
- train/validation/test record sets are disjoint, including across sources;
- `instruction_training` is accepted by the allowlist while a fabricated
  category is rejected.

A real UI build (3 imported fixtures, 11 records, 1,721 tokens, splits 4/3/4,
max sample length 237 tokens) was also exercised in the running application.

## 10. Limitations

- Versioning is per name, not global; two different names can both have v1.
- There is no delete/rollback endpoint; older dataset artifacts remain on disk
  and are intentionally not overwritten by a new build of the same name.
- Token counts are measured with the configured tokenizer artifact at build
  time; changing the tokenizer later does not rewrite an existing dataset.
- Splits are deterministic for a given seed/config/source version, but a
  rebuilt dataset is a new version even when the inputs are unchanged.
