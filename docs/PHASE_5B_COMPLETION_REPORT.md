# NYXO-CODE Phase 5B Completion Report

**Phase:** 5B — Coding Intelligence Data Foundation  
**Status:** Complete for schema, quality, evaluation, and planning scope  
**Stop condition:** Met; no external acquisition, training, model scaling, or
Phase 6 work started.

## A. Executive summary

Phase 5B adds a versioned coding-task schema, provenance-aware coding quality
validation, evaluation-only task records, exact/near leakage detection, a
reproducible baseline runner, storage scenarios, and the required strategy
documents. It uses only original synthetic fixtures. The existing 5M checkpoint,
tokenizer, Phase 3 checkpoint, and Phase 4 artifacts were not modified.

## B–D. Taxonomy and architecture

The documented taxonomy covers fundamentals, generation, completion, debugging,
understanding, refactoring, software engineering, repositories, UI/web,
instruction understanding, requirement analysis, multilingual instructions,
and evaluation-only data. Records support single-turn, multi-turn, code/
explanation, debugging, multi-file, structured requirements, and error-to-fix
forms. Required source/license/hash/preprocessing/split fields keep future
collections auditable while optional context fields avoid an oversized record.

## E. Quality validation

Implemented checks cover strict UTF-8/JSON parsing, empty/truncated content,
language metadata, Python syntax, missing context, unexplained output,
contradictory labels, secrets, personal-data patterns, proprietary markers,
provenance, exact duplicates, and near duplicates. Tests cover Unicode/Hindi,
formatting preservation, invalid Python, duplicate handling, and reports.

## F. Licensing and provenance

No external source was acquired or approved. The original eight-task evaluation
fixture has a separate evaluation-only manifest with an approved original-
project-authored license record and `approved_for_training=false`. External
sources remain blocked pending owner and appropriate legal/privacy review.

## G. Tokenizer

The 512-token artifact remains validation-only and IDs `0–10` remain unchanged.
The 8K/16K/24K/32K fixture comparison remains inconclusive. Fixed Phase 5A
shape estimates put token embedding cost at 2,097,152 / 4,194,304 / 6,291,456 /
8,388,608 parameters respectively; no production vocabulary is selected.

## H. Training objectives

The proposed stages are causal language-model pretraining, coding-focused
training, instruction training, software-engineering training, and quality
refinement. They remain logically separated and percentage-free until approved
representative data and quality measurements exist. No training was started.

## I. Evaluation framework

Implemented versioned evaluation tasks, provenance validation, test-only split
enforcement, exact/near leakage reporting, continuation-only scoring, baseline
metadata, and failure categories. Future executable language/repository checks
require isolated approved fixtures and toolchains.

## J. Current 5M baseline

The preserved Phase 5A checkpoint has 4,935,680 parameters. On eight original
synthetic tasks it scored **0/8** automated passes: four empty continuations and
four expected-content failures. This is a measured baseline limitation, not a
capability claim.

## K. Storage

`configs/evaluation/phase5b_storage_report.json` records analytical scenarios
using the measured 59,336,795-byte checkpoint. Estimated total storage is
approximately 6.72 GiB for a 1 GiB raw corpus, 58.69 GiB for 10 GiB raw, and
289.69 GiB for 50 GiB raw, including processed/tokenized copies, 5% validation,
5% test, eight checkpoints, logs, and temporary workspace. These are estimates;
no data was downloaded.

## L. Files created and modified

Created implementation: `src/training/data/coding.py`, `src/evaluation/`,
`scripts/run_phase5b_baseline.py`, and `scripts/report_phase5b_storage.py`.
Created fixtures/configs: `configs/evaluation/phase5b_synthetic_tasks.jsonl`,
`configs/data/phase5b_evaluation_manifest.json`, and the baseline/storage JSON
reports. Created `tests/phase5b/` and the Phase 5B documentation set. Updated
the live README, project status, roadmap, and decision log.

## M. Test results

Phase 5B tests: **13 passed**. Phase 5A+5B focused tests: **17 passed**.
The core `tests/` suite passes with **73 passed**; model/training focused tests
account for **42 passed**. Compilation and `pip check` are clean. A repository-
wide `pytest -q` additionally collects the pre-existing `studio/backend`
acceptance suite; 8 studio tests fail on tokenizer/context assumptions and
dependent missing state. Phase 5B did not modify `studio/`, so those unrelated
product-suite failures remain outside this phase's change set.

## N. Known limitations

The synthetic fixture is too small to estimate corpus quality, multilingual
balance, tokenizer fertility, contamination risk, or coding capability. Syntax
validation is implemented only for Python; other languages require approved
parsers/toolchains. Secret and personal-data detectors are heuristic. Near
duplicate detection is lightweight and should be replaced or supplemented by a
scalable audited method for large corpora. Storage multipliers are analytical.

## O. Owner approvals required

Approve representative coding sources, licenses and permissions, privacy policy,
production tokenizer experiment/vocabulary, training mixture, compute/storage
budget, and the next training experiment. The current 5M checkpoint must remain
the baseline and must not be overwritten.

Read-only checkpoint verification recorded these hashes:

- Phase 3 reference: `326cab29fc5e462527a338593c6347e5149b60f4fae8b2d8547e396f147b67de`
- Phase 5A baseline: `9f5195bbc8d3f928fec62124917aa1e56754c23f698dc3b18deef77c0da85078`

## P. Recommended next stage

After approval, acquire only the approved representative slices, build an
immutable manifest and quality report, run the 8K/16K/24K/32K tokenizer
comparison, protect a final test set, and run a short data-pipeline/tokenizer
pilot. Do not begin full coding pretraining, increase model size, or begin
Phase 6 until those gates pass.
