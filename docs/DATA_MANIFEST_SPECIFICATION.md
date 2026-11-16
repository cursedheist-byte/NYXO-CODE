# NYXO-CODE Phase 4 Data Manifest Specification

**Schema version:** 1  
**Implementation:** `src/training/data/manifest.py`

## Required manifest fields

```text
schema_version
manifest_id
dataset_version
created_at
purpose
preprocessing_version
owner_approval_reference
approved_for_training
license_records[]
sources[]
```

Each license record contains an identity, name/version, stable locator, rights
status, training/modification/redistribution permissions, restrictions, and
review status. A source record contains:

```text
source_id
source_name
source_locator
snapshot_or_version
acquisition_timestamp
license_record_id
content_hash
file_or_sample_count
language_or_modality[]
preprocessing_version
privacy_review_status
inclusion_or_exclusion_reason
owner_approval_reference
status
```

## Validation rules

- Schema version, manifest identity, purpose, preprocessing version, and approval
  reference are required.
- License and source IDs are unique.
- Every source references a known license.
- Approved manifests require `approved_for_training=true`, approved license
  review, approved privacy review, an included source, a valid SHA-256, and an
  ISO timestamp.
- `verify_sources()` resolves locators below the project root and compares the
  actual source hash before preprocessing.
- A sample must carry its own `source_id`; unknown or missing provenance is
  rejected by strict preprocessing.

## Synthetic fixture

`configs/data/phase4_synthetic_manifest.json` registers the original
`tests/fixtures/phase4_synthetic_samples.jsonl` fixture. Its approval reference
is `PHASE4-AUTHORIZED-SYNTHETIC-FIXTURE`, and its purpose explicitly limits it to
Phase 4 pipeline validation. This is not approval of a production corpus.

## Versioning

Manifest identity and dataset version are included in split assignments,
processed records, training summaries, and Phase 4 checkpoints. Existing
manifests are never silently replaced by the preparation tooling.
