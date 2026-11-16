# Coding Data Quality Specification

Implemented checks are in `src.training.data.coding`. The validator reports
issues and preserves the original record; it never silently repairs code.

## Checks

| Check | Current behavior | Evidence |
| --- | --- | --- |
| UTF-8/JSON corruption | strict decode and object parsing | line-level issue code |
| Empty content/pairs | rejects whitespace-only task content, code, or expected output | `empty_content`, `empty_code`, `empty_expected_output` |
| Truncation | rejects explicit truncation metadata | `truncated_content` |
| Exact duplicates | hashes canonical task content and records the keeper/duplicate | `exact_duplicate` |
| Near duplicates | `SequenceMatcher` threshold is versioned; default `0.92` | `near_duplicate` and pair report |
| Language metadata | checks registered programming-language labels | schema issue |
| Python syntax | `ast.parse` for labeled Python code | `broken_python_code` |
| Missing context | multi-file tasks require files or context | `missing_context` |
| Unexplained output | explanation tasks require explanation/output | `unexplained_output` |
| Contradictory metadata | clarification and ambiguity labels must agree | `contradictory_metadata` |
| Secrets/credentials | private-key, cloud-key, token, password, and API-key patterns across content and metadata | `secret_or_credential` |
| Personal data | email and phone-like patterns | `personal_data` |
| Proprietary/uncertain rights | metadata markers are rejected pending review | `unapproved_proprietary_material` |
| Provenance | source/license/preprocessing/quality checks use the manifest | `schema_or_provenance` |

The existing Phase 4 preprocessing continues to handle invalid UTF-8, corrupt
JSONL, duplicate IDs, source references, and code/Unicode preservation. The
Phase 5B validator is an additional coding-task layer, not a replacement.

## False-positive/false-negative protocol

The current synthetic fixtures verify that known invalid examples are caught;
they do not estimate production precision or recall. After owner-approved data
exists, sample a reviewed audit set stratified by language, task type, and issue
code. Record true/false positives and false negatives, revise thresholds only
with a version change, and retain rejected records plus reasons outside training.
Language parsers that are unavailable locally must be marked `not_checked`, not
reported as valid.

## Preservation rules

Use UTF-8, `ensure_ascii=False`, and newline-preserving serialization. Preserve
indentation, tabs, trailing spaces where meaningful, string literals, comments,
Unicode, and source boundaries. Any transformation must create a new
preprocessing version and retain source record IDs.
