# NYXO-CODE Phase 4 Test Report

**Scope:** synthetic data and pipeline infrastructure only  
**External data acquired:** none

## Test areas

The Phase 4 tests cover:

- manifest schema, source hashes, provenance, license/privacy rejection;
- strict and report-only preprocessing behavior;
- UTF-8 failure, corrupt JSON, Unicode, code indentation, and metadata;
- exact duplicate hashing and near-duplicate similarity with code whitespace;
- deterministic duplicate-aware and source-aware splitting;
- incremental processed-record and tokenizer-batch reading;
- storage measurements;
- checkpoint hashes, retention, metadata, compatibility, and error records;
- telemetry output and failed-run recording;
- gradient accumulation and uninterrupted-versus-resumed training.

## Verification commands

```text
.venv/Scripts/python.exe -m pytest tests/training -q
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe -m compileall -q src scripts tests
.venv/Scripts/python.exe -m pip check
```

The final executed counts and results are recorded in
`docs/PHASE_4_COMPLETION_REPORT.md`.

Final results were **13 Phase 4 tests passed**, **56 full-project tests passed**,
successful compilation, and a clean `pip check`.

## Data boundary

All tests use original local synthetic fixtures. No external dataset, website,
repository, private data, pretrained weight, or paid service was accessed.
