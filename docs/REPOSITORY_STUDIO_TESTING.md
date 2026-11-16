# Repository Studio Testing

**Last verified:** 2026-11-04  
**Status:** studio acceptance suite 28 passed; NYXO-CODE suite 73 passed;
frontend production build passed; live browser walkthrough completed with the
limitations noted in §6.

## 1. Test layers

| Layer | Command | Result |
| --- | --- | --- |
| Studio acceptance (API + real NYXO code) | `cd C:\Users\Antplay\NYXO-CODE && .venv\Scripts\python.exe -m pytest studio/backend/tests -q` | 28 passed in 24.65 s |
| NYXO-CODE suite | `cd C:\Users\Antplay\NYXO-CODE && .venv\Scripts\python.exe -m pytest tests -q` | 73 passed in 16.06 s |
| Frontend type check + production build | `cd studio/frontend && npm run build` | passed; 49 modules; 303.70 kB JS / 27.96 kB CSS |
| Live UI walkthrough | backend `run.py` + Vite dev server, browser DOM snapshots | completed (see §6) |

The acceptance suite uses a temporary workspace and a real SQLite database. It
does not call the network: repositories are local Git fixtures created inside
the temporary workspace. It sets `NYXO_STUDIO_ALLOW_LOCAL_IMPORTS=1` and uses
the real NYXO tokenizer, model, training, and checkpoint code.

## 2. Fixture repositories

`conftest.py` creates six local Git repositories:

| Fixture | Purpose |
| --- | --- |
| `alpha` | MIT; Python source, tests, docs, manifest, near-duplicate file, minified file, lockfile, `.env`, binary image |
| `beta` | GPL-3.0; requires owner licence review |
| `gamma` | No licence; TypeScript + Python + docs; duplicate Python across source |
| `delta` | MIT; planted AWS credentials for secret rejection |
| `zeta` | MIT; 8 generated-looking modules with many functions |
| `eta` | MIT; 8 small unique modules |

Evaluation fixtures are the committed `studio/eval/fixtures/core_v1.jsonl`
(10 fixtures across the nine categories).

## 3. Acceptance criteria mapping

| # | Requirement | Test |
| --- | --- | --- |
| 1 | Import a single repository | `test_single_repository_import` |
| 2 | Import multiple repositories | `test_multiple_repository_import` |
| 3 | Reject an invalid URL | `test_invalid_url_rejected` |
| 4 | Unknown licence requires owner review | `test_unknown_license_requires_owner_review` |
| 5 | File filtering | `test_file_filtering` |
| 6 | Secret detection | `test_secret_detection` |
| 7 | Duplicate detection | `test_duplicate_detection` |
| 8 | Dataset creation | `test_dataset_creation` |
| 9 | Dataset versioning | `test_dataset_versioning` |
| 10 | Provenance | `test_dataset_provenance` |
| 11 | Split separation / no leakage | `test_train_val_test_separation` |
| 12 | Existing tokenizer integration | `test_existing_tokenizer_integration` |
| 13 | Existing model integration | `test_existing_model_integration` |
| 14 | Training configuration validation | `test_training_config_validation` |
| 15 | Training approval gate | `test_training_approval_gate` |
| 16 | GPU and hardware monitoring | `test_gpu_and_hardware_monitoring` |
| 17 | Checkpoint saving and metrics | `test_checkpoint_saving_and_training_metrics` |
| 18 | Checkpoint recovery / resume | `test_checkpoint_recovery_and_resume` |
| 19 | Evaluation reporting | `test_evaluation_reporting` |
| 20 | Restart persistence | `test_app_restart_persistence` |

Additional tests:

| Test | Purpose |
| --- | --- |
| `test_health` | API health and workspace paths |
| `test_existing_tokenizer_integration` | active vocab/ids unchanged; preview round-trip |
| `test_training_dataset_build` | dataset accepted by the Phase 4 training path |
| `test_training_stop_saves_checkpoint` | cooperative stop persists a checkpoint |
| `test_checkpoint_promotion_requires_approved_evaluation` | promotion blocked without an approved passing evaluation |
| `test_tokenizer_candidate_experiment` | candidate trains and the active tokenizer stays unchanged |
| `test_settings_endpoint_roundtrip` | settings update persists; unknown fields rejected |
| `test_logs_and_jobs_available` | logs/jobs populated; no `password` leakage |
| `test_dataset_category_allowlist` | `instruction_training` accepted; fabricated category rejected |

## 4. What the tests assert (summary)

- URL validation rejects private/malformed sources and accepts local fixtures
  only from the fixture root.
- A GPL repository without approval cannot enter a dataset; approval without a
  note is refused; approval with a note changes status and preserves evidence.
- File-level decisions include reasons for minified, lockfile, sensitive,
  binary, too-small, generated, duplicate, and secret cases.
- Dataset builds are licence-aware, versioned, content-hashed, split without
  cross-split duplicates, and contamination-excluded against evaluation
  fixtures.
- Training preflight reports the real model parameter count, random
  initialisation, resolved device, split counts, planned updates, hardware
  safety, and a config hash.
- Training cannot start without `approved=true`, an owner reference, and the
  matching preflight hash; stopping is cooperative and leaves a verified
  checkpoint.
- Resume metadata and compatibility checks reject mismatches.
- Evaluation produces per-category and per-fixture results, reports unit-test
  pass rate as unmeasured (no sandbox), detects dataset/fixture contamination,
  and refuses owner approval when thresholds fail.
- Checkpoint promotion is impossible without a completed, owner-approved,
  threshold-passing evaluation.
- After an app restart, repositories/datasets/checkpoints/evaluations persist
  and unfinished jobs are marked interrupted.

## 5. Live API workflow exercised

In the running application (local fixtures `e2e-alpha`, `e2e-beta`,
`e2e-train`):

1. Imported three repositories through the UI; alpha and train auto-approved
   MIT, beta entered `licence_review`.
2. Approved beta with a written note; it moved to `completed`.
3. Built “E2E Dataset”: 11 records, 1,721 tokens, splits 4/3/4, max sample 237
   tokens, categories 7 code / 3 docs / 1 test.
4. Froze the dataset with an owner reference.
5. Inspected file decisions and rejections in Data Processing.
6. Confirmed active tokenizer: vocab 512, byte-level BPE, special ids 0–10,
   preview round-trip exact, 0 unknowns; dataset token report mean 156.45,
   p90 200, max 237.
7. Training preflight passed (495.1K params, random init, CUDA, frozen
   dataset); approval started a 2-update run that completed with train loss
   5.5753 / validation 5.7654, 800 tokens, ~130 tokens/s, three verified
   checkpoints.
8. Evaluation of step 2 completed: loss 5.8080, exact 0%, syntax 66.7% →
   thresholds not passed; approval was refused and promotion remained blocked;
   contamination clean.
9. Checkpoints page showed integrity verification, SHA-256, resume metadata,
   and the evaluation list.
10. Logs page showed 69 structured events with filters and pagination; the
    Background jobs tab showed completed jobs and a detail modal with
    parameters/result.
11. Settings loaded all groups; changing `max_concurrent_jobs` 2 → 3 saved and
    survived reload; reverting to 2 saved and was confirmed via the API.

The dataset/tokenizer/training/evaluation numbers above come from this
owner-supervised smoke walkthrough and are not a capability claim.

## 6. Browser verification limits

The in-app browser surface used for verification returned
`NATIVE_BROWSER_VIEWPORT_UNAVAILABLE` for screenshot and native click
operations (viewport reported 0×0 / not visible). Verification therefore used
DOM snapshots, form-fill actions, and scripted DOM clicks. All page content,
counts, statuses, dialogs, saves, and API-confirmed persistence above were
observed this way. No screenshot evidence exists; this is a tooling limitation,
not an application failure.

## 7. Reproducing locally

```bat
cd C:\Users\Antplay\NYXO-CODE
.venv\Scripts\python.exe studio\backend\run.py

cd studio\frontend
npm install
npm run dev
```

Local imports are disabled by default. For fixture testing only:

```bat
set NYXO_STUDIO_ALLOW_LOCAL_IMPORTS=1
.venv\Scripts\python.exe studio\backend\run.py
```

Do not set `NYXO_STUDIO_ALLOW_PUBLIC=1` on a shared network.

## 8. Gaps

- No automated browser test runner (Playwright/Selenium); UI verification was
  manual plus DOM scripting.
- No execution sandbox, so unit-test pass rate is intentionally unmeasured.
- Network clone paths are validated in code and by invalid-URL tests but were
  not exercised against a live remote during this verification.
- GPU monitoring was verified on the RTX 5070 present on this machine; no
  non-NVIDIA fallback was tested.
- No long-running training, multi-epoch convergence, or production-scale
  evaluation was run.
