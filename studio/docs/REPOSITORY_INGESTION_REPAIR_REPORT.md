# Repository Ingestion Engine Repair Report

Date: 2026-11-05
Scope: NYXO Repository Training Studio repository ingestion
Status: Repaired, tested, and verified against the live workspace and real GitHub repositories.

No production training was started. No model architecture, tokenizer, dataset, checkpoint,
licence approval, or storage policy was weakened or bypassed.

---

## 1. Executive summary

The unreliable imports were **not** caused by short timeouts or a broken Git installation.
Two independent defects combined:

1. **The file scanner was algorithmically too slow.** Every file (and every chunk) computed a
   64-permutation MinHash signature using 64 separate Python-level `blake2b` calls per
   shingle. A 120 KB source file cost ~361 ms before any I/O or filtering. Large repositories
   therefore stayed in `Inspecting`/`Processing` for hours while the dashboard showed `0/0`,
   because repository counters were only written when the job finished.
2. **All imports shared one two-worker executor with no stage isolation, heartbeats, or stale
   detection.** Two large repositories occupied both workers, so every other queued import
   waited forever. On restart, unfinished jobs were marked `interrupted` but their repositories
   were never requeued, leaving permanent `Pending`/`Processing` rows and duplicate queued jobs.

The repair replaces the executor model with a persistent dispatcher plus independent clone,
inspection, and processing gates, adds heartbeats and timeouts, records live counters, verifies
and retries Git clones, and recovers interrupted repositories on startup. The scanner was
rewritten with vectorized NumPy MinHash and incremental path/limit handling.

Verified outcomes:

- CPython full clone scan: **5,940 tracked files → 917 rejected, 6,400 samples, 25.0 M tokens
  in 112.3 s** (previously 17+ minutes without finishing).
- Live recovery after restart: Flask, FastAPI, and TheAlgorithms/Python all reached `completed`
  with real counts in under a minute.
- Real GitHub end-to-end: `pallets/itsdangerous` completed with **43/50 files and 43 samples**,
  BSD-3-Clause auto-approved.
- Automated tests: **48 passed** (28 existing acceptance + 20 new ingestion-repair scenarios).

---

## 2. Root cause evidence

Baseline captured before any change (live `studio.db`):

| Repository | Status before repair | Counters |
|---|---|---|
| CPython | Processing (old job) | 0/0 |
| REA | Processing (old job) | 0/0 |
| FastAPI | Processing | 0/0 |
| Flask | Pending | 0/0 |
| TheAlgorithms/Python | Pending | 0/0 |
| Full Stack FastAPI Template | Pending | 0/0 |
| Build Your Own X | terminal, manual licence approval | 2/4 files, 13 samples |

Four jobs from 18:11 UTC were still `running`/`queued` at 00:23 local time. The old server log
showed it was genuinely alive but spending **1–2 seconds per FastAPI documentation file**, e.g.:

```text
Inspecting docs_src/query_params/tutorial001_py310.py
Inspecting docs_src/schema_extra_example/tutorial002_py310.py
Inspecting tests/test_security_api_key_header.py
```

A direct benchmark on the actual CPython clone measured:

| Operation | Before | After |
|---|---|---|
| MinHash per 120 KB file | 361 ms | ~22 ms |
| `band_hashes` | 332 ms | not used (band buckets) |
| `scan_secrets` | 39 ms | unchanged (called once, not twice) |

The old code also persisted `files_total/files_accepted/files_rejected/samples` only at the end
of `_process_clone`, which is why the UI showed a frozen `0/0` even while work was happening.

---

## 3. Backend changes

### 3.1 Job engine (`app/services/jobs.py`)

- Replaced the fixed `ThreadPoolExecutor` with a persistent queue, dispatcher thread, and
  dynamic worker threads.
- Added resizable stage gates:
  - `clone` (`max_concurrent_clones`, default 1)
  - `inspection` (`max_concurrent_inspections`, default 2)
  - `processing` (`max_concurrent_processing`, default 2)
  - import worker cap (`max_concurrent_jobs`, default 2)
- Jobs now record `stage`, `attempt`, `last_activity_at`, start/finish timestamps, and errors.
- Workers heartbeat during clone, inspection, and scan loops.
- Watchdog enforces stage timeouts:
  - clone: `clone_timeout_seconds` (default 900)
  - inspection/processing/starting: `processing_timeout_seconds` (default 1800)
  - stalled job → `failed` with an explicit `Stalled in stage '...' for Ns` reason, and its
    repository is marked failed with the same reason.
- Startup recovery:
  - `mark_stale_jobs()` marks jobs owned by a previous process `interrupted`.
  - `recover_interrupted_imports()` requeues `pending/cloning/inspecting/processing`
    repositories without an active job, reusing verified clones.
  - Superseded duplicate jobs are labelled `superseded`, never deleted.
- Duplicate submissions for the same repository return the existing active job instead of
  creating a second queued job.
- Cancellation sets a cooperative cancel event; Git subprocesses are killed as a process tree
  on Windows.
- `/api/jobs/stats` exposes queue length, active workers, gates, limits, running and queued jobs.
  The route is registered before `/api/jobs/{job_id}` so it is not swallowed by the dynamic route.

### 3.2 Git (`app/services/git_service.py`)

- Explicit argument lists only; URLs are never interpolated into a shell command.
- `Popen` with temporary stdout/stderr files (no pipe deadlock), 150 ms polling, cancellation,
  heartbeat callbacks, and timeout kill.
- `GitCommandError` carries exit code, sanitized stderr, timeout/cancel flags, command, duration,
  and transient/permanent classification.
- Credentials and token query parameters are redacted before logging.
- Clone verification checks `.git`, HEAD, empty repository, readable status, and tracked files.
- Retries only transient network failures (`retry_limit`, default 2); auth/not-found errors are
  never retried.
- Local fixtures clone from their validated path; `file://` is retained only for provenance.
- No repository scripts, package installs, or arbitrary commands are executed.

### 3.3 Scanner and discovery (`app/services/repo_intelligence.py`, `app/services/similarity.py`)

- Fast MinHash: one base hash per shingle plus vectorized NumPy linear permutations in blocks of
  eight, with a pure-Python fallback if NumPy is unavailable.
- Path filtering (depth, globs, sensitive names, unsupported types) runs **before** the file cap.
- Per-file reads are capped at `max_file_kb`; the scanner never loads the repository into RAM.
- Live progress: `files_done`, `files_total`, accepted, rejected, samples, tokens.
- Exact limit reporting:
  - file cap: “processed X of Y eligible files … Z eligible files were not inspected”
  - storage cap: exact used/needed vs configured bytes
  - over-size repository: exact working-tree size vs configured MB
  - oversized file: `too_large` per file; the rest of the repository continues
- Near-duplicate detection uses band buckets and verifies only candidates.
- Secret scanning is performed once per file (a duplicate call was removed).

### 3.4 Ingestion pipeline (`app/services/ingestion.py`)

- One persistent job per accepted import, with stage transitions:
  `queued → cloning → inspecting → licence_review | processing → completed | rejected | failed`.
- Accurate `Cloning`, `Inspecting`, `Scanning`, `Deduplicating`, `Writing samples`, `Finalizing`
  states instead of a generic “Processing”.
- Reuses verified clones, removes incomplete clones before cloning, detects empty repositories.
- Enforces free-disk, repository-size, storage, and file/sample limits with explicit reasons.
- Preserves an existing manual licence decision when the licence file SHA is unchanged.
- Batches file-decision persistence in groups of 5,000.
- Writes live counters approximately once per second.
- **Race fix found by the new tests:** rejection branches previously set the repository to a
  terminal `rejected` state *before* deleting the clone, so a user retry could start while the
  old job was still removing files and then fail with `Clone destination already exists`.
  Cleanup now happens before the terminal status is written; clone removal also retries after
  clearing read-only attributes.
- Retry is safe: rejects active repositories/jobs with HTTP 409, resets stage/error/notes, and
  queues a fresh attempt.

### 3.5 Schema and configuration

`app/db.py` performs additive `ALTER TABLE` migrations on startup for existing databases:
`repositories.stage`, `repositories.notes`, `repositories.last_activity_at`,
`jobs.stage`, `jobs.attempt`, `jobs.last_activity_at`. No rows are deleted or rewritten.

`app/models.py` adds the corresponding columns.

---

## 4. New settings and defaults

All values are persisted in `studio/config/studio.json`, validated server-side, and exposed at
`GET /api/settings/ingestion` with description, default, recommended value, unit, and min/max.

| Setting | Default | Recommended | Notes |
|---|---:|---:|---|
| `max_concurrent_jobs` | 2 | 3 | Active imports |
| `max_concurrent_clones` | 1 | 1 | Parallel Git subprocesses |
| `max_concurrent_inspections` | 2 | 2 | Licence/metadata inspections |
| `max_concurrent_processing` | 2 | 2 | File scanners |
| `max_repository_mb` | 300 | 1024 | Working tree after shallow clone |
| `max_file_kb` | 512 | 1024 | Per-file cap; larger files rejected individually |
| `max_files_per_repository` | 20000 | 100000 | Eligible-file cap with explicit note |
| `max_processing_storage_mb` | 4096 | 8192 | Workspace storage cap |
| `max_total_samples` | 200000 | 200000 | Sample-writing cap with explicit note |
| `clone_timeout_seconds` | 900 | 900 | Kills the process tree |
| `processing_timeout_seconds` | 1800 | 1800 | Heartbeat/stall limit |
| `retry_limit` | 2 | 2 | Transient clone retries |
| `auto_retry` | false | true | Reserved; restart recovery is always automatic |
| `max_sample_chars` | 4000 | 8000 | Sample chunk size |
| `max_directory_depth` | 32 | 32 | Deeper paths rejected |
| `min_free_disk_gb` | 5 | 10 | Refuses imports below this |

The values already chosen by the owner in the live config (`max_repository_mb=2000`,
`max_file_kb=5120`, `max_files_per_repository=200000`, `clone_timeout_seconds=900`,
`max_concurrent_jobs=2`) were preserved. New fields take their defaults without a restart.

---

## 5. Frontend changes

### Repositories page

- **Ingestion engine** strip: queue length, active imports, clone gate, inspection gate,
  processing gate, configured timeouts.
- Table shows status **plus stage**, a live progress bar while queued/running, accepted/total
  files, rejected count, samples, and **last activity** (not just `updated_at`).
- `Cloning`/`Inspecting`/`Scanning` are visible before any files are discovered.
- Repository detail shows:
  - current stage, live job message, attempt count, last activity
  - final error and notes (including exact limit notes)
  - retry attempts, action buttons for **Retry**, **Reprocess**, **Cancel import**,
    **View logs**, **Refresh**
  - licence review panel unchanged, manual decisions preserved.
- Job history no longer displays a redundant “Completed · Completed” stage.

### Settings page

- New **Repository ingestion engine** section driven entirely by backend metadata.
- Each field shows current value, unit, description, default, recommended value, and allowed
  range. Boolean settings render as toggles.
- The old duplicated generic “Limits” card is replaced by a focused **Resource guardrails** card.
- The save path sends all new limits; the backend calls `reconfigure()` immediately.

Build verified with `tsc --noEmit` and `vite build`.

---

## 6. Tests performed

### 6.1 New suite — `backend/tests/test_ingestion_repair.py` (20 tests)

| # | Scenario | Result |
|---|---|---|
| 1 | Small valid repository completes with live counts | pass |
| 2 | Large repository (150 files) processes incrementally and completes | pass |
| 3 | Invalid URL schemes and embedded credentials rejected | pass |
| 4 | Git timeout is reported and classified transient | pass |
| 5 | Clone failure reports non-zero exit code and stderr | pass |
| 6 | Empty repository rejected with reason | pass |
| 7 | Missing licence stays in owner review (no auto-approval) | pass |
| 8 | Recognised MIT licence auto-approved | pass |
| 9 | Oversized file rejected individually, other files continue | pass |
| 10 | Excessive file count capped with exact skipped-file note | pass |
| 11 | Worker exception marks job failed with the exception | pass |
| 12 | Cancellation stops a running job | pass |
| 13 | Stale processing job fails via watchdog with “Stalled” reason | pass |
| 14 | Retry after policy failure completes | pass |
| 15 | Duplicate URL and duplicate active submission are deduplicated | pass |
| 16 | Concurrent imports both complete; gates return to zero | pass |
| 17 | Ingestion settings round-trip, persist to config, validate unsafe values | pass |
| 18 | Restart marks jobs interrupted and requeues the repository | pass |
| 19 | Incomplete clone is replaced safely and leftovers removed | pass |
| 20 | End-to-end counts are truthful (files, samples, commit parity) | pass |

### 6.2 Full suite

```text
48 passed in 61.64s
```

This includes the 28 pre-existing acceptance tests (tokenizer, model, datasets, training,
checkpoints, evaluation, restart persistence, logs).

### 6.3 Performance verification

Actual CPython clone, full scan with the repaired scanner:

```text
tracked 5940
discovered 5940, rejected 917, samples 6400, tokens 24,987,367
storage 107.2 MB
elapsed 112.29s
```

No whole-repository buffering; progress was emitted during scanning.

### 6.4 Real GitHub verification (not mocked)

| Repository | Result |
|---|---|
| `pallets/itsdangerous` | **completed** — 43/50 files, 43 samples, BSD-3-Clause auto-approved, commit `672971d66a2e` |
| `octocat/Hello-World` | **rejected truthfully** — only a 13-byte README, rejected as `too_small`, no samples |

### 6.5 Browser verification

- Repositories page renders the ingestion strip with real queue/gate values.
- Status column shows stage and progress; last activity is populated.
- Repository modal shows licence auto-approval, file counts, languages, job history.
- Settings page renders all 16 ingestion fields with descriptions, defaults, recommended values,
  and ranges; “Save settings” is available.
- One UI defect found and fixed during browser review: first-attempt jobs displayed “attempt 2”.

---

## 7. Live recovery results

Before restart, the database and config were backed up with SQLite's online backup API to:

```text
studio/workspace/backups/pre-repair-20261105-002342/
```

The old backend (PID 17804) was stopped and the repaired backend was started from the project
virtual environment. Startup marked 4 old jobs as `interrupted` and requeued 3 recoverable
repositories. No repository rows, datasets, runs, checkpoints, or licence approvals were deleted.

Final live state:

| Repository | Status | Files | Samples | Licence |
|---|---|---:|---:|---|
| itsdangerous (new) | completed | 43/50 | 43 | BSD-3-Clause approved (auto) |
| Hello-World (new) | rejected | 0/1 | 0 | no licence; 13-byte README |
| flask | completed | 200/236 | 203 | BSD-3-Clause approved (auto) |
| TheAlgorithms/Python | completed | 1466/1737 | 1584 | MIT approved (auto) |
| fastapi | completed | 2692/3235 | 2736 | MIT approved (auto) |
| full-stack-fastapi-template | completed | 186/252 | 189 | MIT approved (auto) |
| cpython | licence_review | 5037/5940 | 26012 | GPL-2.0 pending |
| build-your-own-x | completed | 2/4 | 13 | no licence; **manual approval preserved** |
| rea | completed | 7004/7148 | 20209 | MIT approved (auto) |
| e2e-alpha / e2e-beta / e2e-train | completed | unchanged | unchanged | unchanged |

Preservation checks:

```text
datasets: 1
training runs: 1
checkpoints: 3
active/queued jobs: 0
interrupted jobs retained for audit: 4
duplicate active jobs per repository: none
```

`cpython` remains in `Licence Review` (GPL-2.0, pending) and was **not** auto-approved.
`build-your-own-x` remains manually approved for “No license detected”.

---

## 8. Files modified

Backend:

- `studio/backend/app/config.py`
- `studio/backend/app/models.py`
- `studio/backend/app/db.py`
- `studio/backend/app/main.py`
- `studio/backend/app/services/jobs.py`
- `studio/backend/app/services/git_service.py`
- `studio/backend/app/services/similarity.py`
- `studio/backend/app/services/repo_intelligence.py`
- `studio/backend/app/services/ingestion.py`
- `studio/backend/app/api/logs.py`
- `studio/backend/app/api/serializers.py`
- `studio/backend/app/api/repositories.py`
- `studio/backend/app/api/settings.py`

Frontend:

- `studio/frontend/src/pages/Repositories.tsx`
- `studio/frontend/src/pages/Settings.tsx`

Tests and documentation:

- `studio/backend/tests/test_ingestion_repair.py` (new, 20 scenarios)
- `studio/docs/REPOSITORY_INGESTION_REPAIR_REPORT.md` (this report)

No changes were made to model architecture, tokenizer artifacts, training code, checkpoint
retention, dataset contents, or licence policy.

---

## 9. Restart and use

### Start the backend

```powershell
cd C:\Users\Antplay\NYXO-CODE\studio\backend
C:\Users\Antplay\NYXO-CODE\.venv\Scripts\python.exe run.py
```

Loopback-only binding is enforced. Startup automatically:

1. migrates additive columns,
2. starts the dispatcher and gates,
3. marks previous-process jobs `interrupted`,
4. requeues recoverable repositories with verified clones reused.

### Verify

```powershell
curl http://127.0.0.1:8000/api/health
curl http://127.0.0.1:8000/api/jobs/stats
curl http://127.0.0.1:8000/api/settings/ingestion
```

### Change ingestion limits

Use **Settings → Repository ingestion engine**. Values validate immediately and take effect
without a restart. Unsafe values (for example `max_concurrent_jobs=10000`) return HTTP 400.

### Retry or cancel

Open a repository row. **Retry import** resets terminal failures, **Cancel import** appears only
while a job is running, and **View logs** opens the event stream. A retry cannot start a second
concurrent job for the same repository.

---

## 10. Remaining limitations

- **Licence review is still a human gate.** CPython remains `licence_review` for GPL-2.0; this is
  intentional and was not changed. Heuristic licence detection can still be wrong; unknown and
  copyleft licences always require an owner decision.
- **`auto_retry` is a stored preference without a background retry scheduler.** Restart recovery
  is automatic. Transient clone failures are retried inline up to `retry_limit`; a permanently
  failing job after that needs a manual retry.
- **Progress is throttled to roughly one update per second** to avoid SQLite write pressure.
  Very fast small repositories may jump from 40% to complete without an intermediate frame.
- **The pre-repair CPython scan result was preserved, not recomputed.** The repaired scanner was
  benchmarked separately on the same clone (112.3 s). Re-running CPython would replace its
  existing decisions and samples, so it was left untouched.
- **Repository-to-job lookup in the list endpoint scans the most recent 500 jobs.** This is
  bounded and appropriate for a local studio; a dedicated indexed column would be the next step
  if history grows much larger.
- **Old interrupted jobs remain in the audit trail.** They are not deleted.
- **Real-network verification used GitHub specifically.** Network timeouts and retry behaviour are
  tested deterministically; slow-host behaviour still depends on the remote and the configured
  timeout.
- Production training was not started and is still gated by the existing preflight and owner
  approval flow.
