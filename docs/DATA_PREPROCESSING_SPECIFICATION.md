# NYXO-CODE Phase 4 Data Preprocessing Specification

**Implementation:** `src/training/data/preprocessing.py`  
**Transformation version:** `phase4-preprocess-0.1`

## Input and output

Input is UTF-8 JSONL. Each record requires:

```json
{"id":"sample-id","source_id":"manifest-source","text":"exact source text"}
```

Optional coding metadata includes programming language, content type, task
category, difficulty, framework, input/output structure, context requirements,
instruction language, and clarification requirement.

Output records retain the exact `text`, add a SHA-256 content hash, preserve the
source ID, attach deterministic metadata, and record the preprocessing version.

## Quality checks

- Strict UTF-8 decoding; invalid byte sequences are reported.
- JSON object parsing; malformed JSON and non-object records are reported.
- Non-empty sample IDs and string text are required.
- Missing or unknown source IDs are rejected.
- Empty/whitespace-only samples are rejected by default.
- Explicit `truncated=true` records and samples over the configured character
  limit are rejected; text is never silently truncated.
- Duplicate sample IDs are rejected.
- Language and programming-language metadata are preserved when supplied and
  conservatively inferred when absent.

The implementation does not lowercase, normalize Unicode, collapse whitespace,
rewrite code, or remove indentation/newlines. Near-duplicate comparison has a
separate whitespace policy and never mutates stored text.

## Error behavior

`strict=True` fails the preprocessing operation on the first invalid record.
`strict=False` writes valid records and returns a report containing every issue;
an approved training run must still reject a report with rejected records.

## Synthetic result

The original Phase 4 fixture contains 16 records. Preparation accepted all 16,
rejected 0, and preserved Python indentation, Devanagari, Hinglish, mixed-script
text, and emoji.
