# NYXO Repository Training Studio — Completion Report

**Date:** 2026-11-04  
**Owner:** Varun / NYXO-CODE  
**Status:** platform implemented, locally tested, awaiting owner approval for any
production use. No production training was started.

## 1. Summary

A locally hosted application now covers the requested pipeline:

repository import → licence review → filtering, secret scanning, and
deduplication → versioned dataset construction → tokenizer analysis and
candidate experiments → approval-gated NYXO training → GPU/resource monitoring
→ checkpoint verification, recovery, and promotion gates → fixed-fixture
evaluation with explicit thresholds and owner approval.

The Studio reuses NYXO-CODE's actual tokenizer, dataset manifest,
preprocessing, deduplication, split, model, training, and checkpoint code. It
does not introduce a second model or dataset format.

Ten UI sections are implemented: Overview, Repositories, Data Processing,
Datasets, Tokenizer, Training, Evaluation, Checkpoints, Logs, Settings.

## 2. Deliverables

### Backend

`C:\Users\Antplay\NYXO-CODE\studio\backend`

- FastAPI app with routers for overview, repositories, datasets, tokenizer,
  training, evaluation, checkpoints, logs, jobs, settings, health.
- Services for ingestion, repository intelligence, licence detection, dataset
  construction, tokenizer analysis, training, checkpoints, evaluation,
  monitoring, jobs, events, Git, security, and similarity.
- SQLAlchemy models for repositories, files, datasets, jobs, event logs,
  training runs, checkpoints, evaluations, tokenizer candidates, approvals,
  and app state.
- Loopback-only launcher (`run.py`).
- Acceptance suite with local Git fixtures (`tests/`).

### Frontend

`C:\Users\Antplay\NYXO-CODE\studio\frontend`

- React 18 + TypeScript + Vite + Tailwind, dark navy/charcoal theme with
  ice-blue/lavender accents, responsive layout, hash routing.
- Pages for all ten sections; polling hooks for live job/training state;
  approval forms with explicit references.

### Configuration and workspace

- `studio/config/studio.json` — persisted limits, processing, training, and
  evaluation settings; paths and binding read-only in the UI.
- `studio/eval/fixtures/core_v1.jsonl` — 10 fixed evaluation fixtures covering
  the nine requested categories.
- `studio/workspace/` — clones, samples, licence copies, datasets, runs,
  tokenizer candidates, and SQLite database.

### Documentation

- `REPOSITORY_STUDIO_ARCHITECTURE.md`
- `REPOSITORY_INGESTION_SPECIFICATION.md`
- `REPOSITORY_LICENSING_POLICY.md`
- `CODE_DATA_PROCESSING_SPECIFICATION.md`
- `DATASET_VERSIONING_SPECIFICATION.md`
- `NYXO_TRAINING_INTEGRATION.md`
- `REPOSITORY_STUDIO_SECURITY.md`
- `REPOSITORY_STUDIO_TESTING.md`
- this report
- `PROJECT_STATUS.md` updated with verified Studio work only

## 3. Verified test results

| Check | Result |
| --- | --- |
| Studio acceptance suite | **28 passed** in 24.65 s |
| NYXO-CODE suite | **73 passed** in 16.06 s |
| Frontend `tsc --noEmit && vite build` | **passed**; 49 modules; 303.70 kB JS, 27.96 kB CSS |
| Live import/review/dataset/training/evaluation walkthrough | completed (details below) |

All 20 requested acceptance tests are covered by named tests in
`studio/backend/tests/test_acceptance.py`; eight additional tests cover
health, tokenizer integration, training dataset compatibility, cooperative
stop, promotion denial, candidate tokenizer isolation, settings, and log
hygiene. See `REPOSITORY_STUDIO_TESTING.md` for the mapping.

## 4. Live walkthrough evidence

Performed against the running backend and Vite dev server with three local Git
fixtures (`e2e-alpha` MIT, `e2e-beta` no licence, `e2e-train` MIT):

- Repositories imported through the UI; beta entered `licence_review`, was
  approved with a written note, and moved to `completed`.
- Dataset “E2E Dataset” built: 11 records, 1,721 tokens, splits 4/3/4, max
  sample 237 tokens, category mix 7 code / 3 docs / 1 test; frozen with an
  owner reference.
- Data Processing displayed file decisions, including `too_small` rejections,
  and token counts.
- Active tokenizer unchanged at vocab 512, byte-level BPE, special ids 0–10;
  preview round-trip exact with 0 unknown tokens; dataset token analysis mean
  156.45, p90 200, max 237.
- Training preflight: 495.1K parameters, random initialisation, CUDA, frozen
  dataset, 2 planned updates, matching config hash. Owner approval started run
  `bfda209c…`, which completed 2 steps (loss 5.5753, validation 5.7654, 800
  tokens, ~130 tokens/s) and produced three verified checkpoints.
- Evaluation of the step-2 checkpoint: validation loss 5.8080, exact match 0%,
  syntax 66.7% (< 80% threshold) → thresholds not passed. Owner approval was
  refused by the backend and promotion stayed blocked. Contamination check was
  clean.
- Checkpoints page showed integrity, SHA-256, metadata, resume information, and
  evaluations. Logs showed 69 events with filters and pagination; job detail
  showed parameters and result. Settings saved `max_concurrent_jobs` 2 → 3,
  survived reload, and reverted to 2 with API confirmation.

These are wiring and gate demonstrations on tiny fixtures, not capability
results.

## 5. Safety and approval behaviour

Confirmed by code and tests:

- bind defaults to `127.0.0.1`; public bind requires a deliberate override;
- no endpoint accepts shell commands or arbitrary filesystem paths;
- repository URLs are validated (public hosts only; no credentials; no
  fragments; private/loopback rejected);
- Git uses explicit argument lists and a hardened environment;
- imported code is never executed, installed, or used to run tests;
- licence approval requires a note; unknown/GPL/conditional licences stay in
  review;
- dataset freeze, training start, evaluation approval, checkpoint promotion,
  and tokenizer candidate approval all require owner references;
- training requires a passing preflight plus a matching config hash, a frozen
  dataset, and random initialisation;
- training never starts automatically after import or dataset build;
- the tokenizer is never replaced automatically;
- checkpoint promotion requires a completed, owner-approved, threshold-passing
  evaluation;
- checkpoints are never automatically deleted and protected paths are passed to
  the checkpoint manager;
- evaluation never executes generated code and reports unit-test pass rate as
  unmeasured.

## 6. Explicitly not done

- No production or representative-data training.
- No pretrained weights downloaded or used.
- No public deployment, remote access, authentication layer, or TLS.
- No automatic dataset acquisition.
- No code execution sandbox, so unit-test pass rate is not measured.
- No benchmark or capability claim from the smoke run.
- No checkpoint deletion or promotion in the walkthrough.
- No tokenizer replacement; candidate experiment remains an experiment.
- No live remote Git clone was exercised during browser verification (network
  clone logic is covered by validation and unit-level paths, not a live
  remote).

## 7. Known limitations

- Licence and secret detection are heuristic; they are evidence, not legal or
  malware analysis.
- Near-duplicate detection is MinHash-based, not semantic.
- Only UTF-8 text is processed; non-UTF-8 source is rejected.
- Evaluation supports Python AST syntax checks only; other languages report
  syntax as unmeasured.
- ETA is shown only with reliable measured throughput; otherwise it is
  explicitly unavailable.
- GPU metrics depend on NVML/torch; only the local RTX 5070 was verified.
- The UI was verified through DOM snapshots and scripted clicks because the
  in-app browser viewport returned `NATIVE_BROWSER_VIEWPORT_UNAVAILABLE` for
  screenshots and native clicks; no screenshot evidence exists.
- The app is single-owner and unauthenticated by design; do not expose it.

## 8. Conflict with the standing phase rules

`docs/AI_AGENT_RULES.md` (Phase 5B) says the agent must not “build a web,
desktop, or API product” and must not proceed without owner approval. This
Studio was explicitly commissioned by the owner in this task, runs only on
loopback, does not train on production data, and does not publish or deploy
anything. It is therefore treated as an owner-authorized local tool inside the
existing phase, not a phase transition. The rules file itself was not silently
rewritten.

## 9. Owner decisions still required

1. Approve or reject the nine Studio documents and the scope of the local tool.
2. Decide whether to keep the demo/test repositories and the “E2E Dataset” in
   `studio/workspace` or purge them before real use.
3. Approve representative data sources, their licences, and a training corpus.
4. Approve any tokenizer candidate before it is used for a real run.
5. Approve each future training run from its preflight summary.
6. Decide when evaluation thresholds should change; raising them never
   auto-promotes a checkpoint.
7. Decide whether a code-execution sandbox is in scope for unit-test pass rate.

## 10. Final statement

The platform is finished for the requested scope, tested at the API and
integration level, built successfully for production, and exercised through the
UI on local fixtures. Actual production training has **not** been started. The
Studio is ready for owner review and explicit approval before any real corpus
or run is used.
