# Data Source and Licensing Register

**Phase 5B status:** No external source is approved or acquired.

## Current registered fixture

| Source ID | Locator | Rights status | Privacy | Training status |
| --- | --- | --- | --- | --- |
| `phase5b-original-evaluation` | `configs/evaluation/phase5b_synthetic_tasks.jsonl` | Original project-authored; review record present | Approved | Evaluation-only; not a training corpus |

The complete machine-readable record is
`configs/data/phase5b_evaluation_manifest.json`. Its manifest sets
`approved_for_training=false` and restricts use to harness validation.

The existing Phase 4 original synthetic fixture remains separately governed by
`configs/data/phase4_synthetic_manifest.json` and its restrictions.

## Required register fields for future sources

Every candidate must record source name, official locator, provider, snapshot or
version, acquisition date/method, license name/version/locator, commercial
training permission, modification permission, redistribution restriction,
attribution and share-alike duties, privacy risk, access/terms restrictions,
intended use, known limitations, transformation version, content hash, review
identity, and owner approval reference.

The register distinguishes **technically accessible**, **legally reviewed**,
**approved for acquisition**, and **approved for training**. A public URL or
permissive-looking label does not move a source through those states. Unclear
permissions remain `needs_review`; this document makes no legal conclusion.

## Approval gate

Do not scrape repositories or websites, download public code/documentation
corpora, use private/user files, generate external-model data, or publish data
from this phase. The owner must approve each source and the resulting training
manifest after technical and appropriate legal/privacy review.
