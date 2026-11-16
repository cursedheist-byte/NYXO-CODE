# Coding Task Schema v1

Implemented by `src.training.data.coding.CodingTaskRecord`.

## Required fields

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer schema identity; current value is `1`. |
| `sample_id` | Stable unique record identity. |
| `task_type` | Single-turn, multi-turn, debugging, completion, repository, or related task form. |
| `task_category` | Logical coding/understanding category. |
| `instruction` | User request or task statement, preserved verbatim. |
| `language` | Natural-language instruction label, including mixed-language labels. |
| `source_id` | Source manifest reference. |
| `license_record_id` | License register reference; must match the source. |
| `content_hash` | SHA-256 of canonical task content. |
| `preprocessing_version` | Transformation contract identity. |
| `quality_status` | `pending`, `approved`, `needs_review`, or `rejected`. |
| `split_id` | `train`, `validation`, `development`, `test`, or `evaluation`. |

## Optional content fields

`input_context`, `programming_language`, `code`, `expected_output`,
`explanation`, `difficulty`, `required_context`, `ambiguity_status`,
`clarification_required`, `turns`, `files`, `tests`, `source_record_ids`,
`evaluation_only`, and free-form `metadata` are included only when relevant.
Multi-file records use `{path, content, role?}` entries and must not duplicate
paths. Multi-turn records use `{role, content}` entries.

The schema supports single-turn coding, multi-turn instruction, code/explanation,
debugging, multi-file, structured-requirement, error-to-fix, and evaluation-only
records without forcing every record to carry all fields.

## Validation rules

- Content is never normalized or rewritten by validation.
- The content hash must match the canonical UTF-8 representation.
- Programming-language labels must use the documented registry.
- A code task must provide code or an expected output; explanation tasks need
  code and an explanation/output.
- `clarification_required` must agree with ambiguity metadata.
- Multi-file tasks require file/context payload.
- Evaluation-only records cannot use the training split.
- Training validation additionally requires an approved manifest, reviewed
  license, matching source license, approved quality status, and matching
  preprocessing version.

## Provenance

Generated or transformed records retain `source_record_ids` where applicable.
The manifest remains the authority for source locator, snapshot, content hash,
privacy status, license permissions, and owner approval. A schema-valid record
with unapproved provenance is not training-ready.
