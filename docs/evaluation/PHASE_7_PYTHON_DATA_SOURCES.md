# Phase 7 — Python Data Sources and Corpus v4 Provenance

Created 2026-11-08. This report covers every external source used for the Python
specialist corpus `nyxo-code-python-corpus-v4`, its license verification, the
filters applied, and the measured composition. All numbers are copied from
`studio/workspace/datasets/nyxo-code-python-corpus-v4/manifest.json`
(dataset_id `6f037ef806dc2831e255fe1f9aef8886`) and the acquisition index at
`studio/workspace/external/sources/acquisition.json`.

## 1. Selection rules

A source was accepted only when all of these held:

1. An explicit, recognised license (SPDX identifier) could be verified from the
   source itself — the repository `LICENSE` file or the dataset card.
2. The license permits training use without non-commercial, share-alike, or
   research-only restrictions.
3. The data is Python source or Python instruction data, not mixed-language.
4. Records could be validated locally (`ast.parse`) and deduplicated.

Unknown, missing, `NOASSERTION`-only, CC-BY-NC, gated, or custom-research
licenses were excluded. No dataset was used merely because it was large.

## 2. GitHub repositories (source code, tests, real projects)

Acquired as commit-pinned tarballs by `scripts/acquire_python_sources.py`, which
keeps only `.py` files plus `LICENSE`/`NOTICE`, records the commit, hashes every
license file, and deletes the tarball after extraction.

| Repository | License | Commit | .py files | Extracted | Units used |
| --- | --- | --- | --- | --- | --- |
| python/cpython | PSF-2.0 (manual LICENSE review) | a497a11c46c2 | 2,383 | 44.2 MB | 8,000 |
| django/django | BSD-3-Clause | a1f2b45ce5a3 | 2,943 | 19.6 MB | 6,957 |
| pandas-dev/pandas | BSD-3-Clause | f1a97d356d8b | 1,442 | 25.2 MB | 6,000 |
| numpy/numpy | BSD-3-Clause (manual LICENSE review) | 80049a0ec1e2 | 496 | 9.5 MB | 3,409 |
| scikit-learn/scikit-learn | BSD-3-Clause | 6e37063f7ab7 | 965 | 15.6 MB | 5,000 |
| sqlalchemy/sqlalchemy | MIT | 51ba71159b7e | 679 | 21.3 MB | 3,245 |
| pydantic/pydantic | MIT | b947584cc89e | 3,157 | 8.6 MB | 4,500 |
| pytest-dev/pytest | MIT | bc14038c4065 | 274 | 3.9 MB | 2,170 |
| psf/black | MIT | b4f1fcae4882 | 423 | 5.7 MB | 1,157 |
| psf/requests | Apache-2.0 | 3c7baaa05ab4 | 37 | 0.4 MB | 186 (validation) |
| pallets/flask | BSD-3-Clause | 49943b5a9441 | 83 | 0.6 MB | 530 (validation) |
| encode/httpx | BSD-3-Clause | b5addb64f016 | 60 | 0.6 MB | 661 |

License evidence: `studio/workspace/external/sources/acquisition.json` stores, for
every repository, the SPDX id, default branch, download timestamp, license name,
and SHA-256 of each license file. GitHub's SPDX detector returned `NOASSERTION`
for CPython and NumPy, so their `LICENSE`/`LICENSE.txt` text was reviewed
manually and the override is recorded (`license_verification:
"manual review of LICENSE text"`).

Extraction keeps only top-level `def`, `async def`, and `class` nodes obtained
through `ast.get_source_segment`, so indentation, decorators, and complete bodies
are preserved. Methods stay inside their owning class. `psf/requests` and
`pallets/flask` are used exclusively as validation repositories.

## 3. External datasets

### 3.1 Magicoder-OSS-Instruct-75K (Python subset)

- Source: https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K
- License: MIT, stated in the saved dataset card
  (`studio/workspace/external/ise-uiuc__Magicoder-OSS-Instruct-75K.README.md`).
- Revision: `5f839b1f368a76b161028bb9edff055db34022b2`.
- File: `data-oss_instruct-decontaminated.jsonl` (203.2 MB).
- Python rows scanned: 38,284; rows accepted: **13,161**.
- Rejected: 504 rows without a Python fence; the rest failed syntax, length
  (510-token cap), stdlib-only imports, secret heuristics, round-trip, or
  duplicate checks.

### 3.2 CodeFeedback-Filtered-Instruction (Python subset)

- Source: https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction
- License: Apache-2.0, stated in the saved dataset card
  (`studio/workspace/external/m-a-p__CodeFeedback-Filtered-Instruction.README.md`).
- Revision: `a08c213a9748c66c15d0225814be80a2e77adf4a`.
- File: `CodeFeedback-Filtered-Instruction.jsonl` (371.2 MB).
- Python rows scanned: 104,848; rows accepted: **33,092**.
- Rejected: 22,534 answers had no fenced code block; 12,912 duplicates; 2,831
  invalid syntax; 24,261 non-stdlib imports; 33,300 over the 510-token limit;
  645 secret-like or minified; 24 failed round-trip.

### 3.3 APPS (train split)

- Source: https://huggingface.co/datasets/codeparrot/apps
- License: MIT, stated in the saved dataset card
  (`studio/workspace/external/codeparrot__apps.README.md`).
- Revision: `21e74ddf8de1a21436da12e3e653065c5213e9d1`.
- File: `train.jsonl` (107.1 MB).
- Rows scanned: 5,000; rows accepted: **137**.
- Only accepted solutions that read input from stdin (`input(`/`stdin`), fit the
  context, parse, and import stdlib only. Automated solutions were not executed
  during preparation; provenance records `executed: false`.

### 3.4 Evaluated but not used for training

- `openai/openai_humaneval` and `google-research-datasets/mbpp` cards were saved
  for reference only. No data was downloaded, and they are not part of this
  corpus; HumanEval/MBPP remain candidate external evaluation sets only.

## 4. Prior NYXO corpus v3 (Python units)

The previous 60-repository corpus contributed Python units already licensed and
structurally split. 45,863 records were scanned from the train shard and the
validation shard.

**77,713 units were rejected as unparseable standalone code.** These were
methods extracted inside a class body and stored with their original
indentation; without the owning class they cannot be reconstructed and would
teach the model to emit indented code with no scope. This was the cause of the
36,534 invalid-code records found in the first v4 build. 28,632 clean units
remain and are re-split deterministically by SHA-256 of source path/line, so the
legacy v3 split no longer dictates v4's split.

## 5. Generated data kept separate

- **Authored curriculum:** 246 records (levels 1–6, English and Hinglish) from
  `scripts/curriculum_data`. Syntax-checked with `ast.parse`; every record
  carries `origin: generated`, `executed: false`.
- **Docstring-derived instructions:** 1,500 records with `origin: derived`.
  The instruction is generated from the first docstring sentence of a sourced
  unit, and the response is that unit's code. Capped at 25% of the sourced
  instruction pool and at 1,500 records, because earlier cycles showed that
  docstring-style prompts teach docstring writing more than task solving.

Sourced and generated records are never mixed without provenance: every record
has `origin`, and sourced records carry license, repository, commit, path, and
line or dataset row identifiers.

## 6. Filtering and cleaning

Applied to every record before acceptance:

- Exactly one complete syntactic unit per record; no chunk-boundary cuts.
- `ast.parse` validation of the response; instruction responses must be valid
  standalone Python.
- Tokenizer round-trip check (`decode(encode(text)) == text`), which also
  removes any text containing the unroundtrippable `<code>`/`</code>` specials.
- 510-token text cap (512 with BOS/EOS), so no truncation during training.
- Minimum response length 6 tokens.
- Deduplication by SHA-256 of full text plus task type, and cross-split text
  reconciliation so the same text can never appear in both splits.
- Secret heuristics (AWS keys, private keys, password/token assignments, JWTs),
  generated-file markers (`auto-generated`, `do not edit`, `_pb2.py`, `.pyi`),
  vendored/build directories, and lines longer than 500 characters.
- Instruction answers restricted to stdlib imports (`sys.stdlib_module_names`);
  this keeps instruction data verifiable and aligned with the benchmark's scope.
- Hard benchmark gate: no normalized response may equal any benchmark expected
  answer. The independence check additionally scans both splits for benchmark
  instruction text; final result 0 exact and 0 prompt matches.

## 7. Final composition

`nyxo-code-python-corpus-v4`, dataset_id `6f037ef806dc2831e255fe1f9aef8886`:

| Split | Records | Tokens | Code pool | Instruction pool |
| --- | --- | --- | --- | --- |
| train | 114,894 | 24,160,746 | 68,623 | 46,271 |
| validation | 3,689 | 819,304 | 1,824 | 1,865 |

Train by origin: sourced 68,623, sourced_external 44,538, derived 1,500,
generated 233. Languages: Python code (all code records), English and Hinglish
instructions (authored `language: en|hi`). No JavaScript/TypeScript/HTML/CSS/
Rust/Go/Java/C++ is present.

Validation is 3.2% of records, hash-assigned; the two validation repositories
(requests, flask) are excluded from every training list.

## 8. Verification results

- `docs/evaluation/phase7_python_corpus_v4_diagnostic.json`: 0 failures in
  train and validation, 0 sample-id overlap, 0 shared text across splits, 0
  duplicate keys, 0 benchmark matches. **passed: true**.
- `docs/evaluation/phase7_python_benchmark_independence_v4.json`: 0 exact
  response matches, 0 instruction-prompt matches. **passed: true**.
- Build log: `studio/workspace/datasets/corpus_v4_build.log`; stage caches in
  `studio/workspace/datasets/nyxo-code-python-corpus-v4.cache/` allow an
  auditable rebuild without re-downloading.

## 9. Known limitations

- The 8K byte-level BPE tokenizer is shared with earlier phases; it was kept so
  historical checkpoints and reports stay comparable. It is not Python-tuned.
- APPS contributes few records because of the stdin/stdlib/length filters.
- Docstring-derived instructions can be stylistically repetitive; they are
  capped and tracked as `derived`, not treated as independent human data.
- No generated code has been executed. Functional correctness is therefore not
  independently verified; all code validity claims are syntactic only.
