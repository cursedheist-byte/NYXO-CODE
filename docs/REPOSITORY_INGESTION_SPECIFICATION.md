# Repository Ingestion Specification

**Implementation:** `studio/backend/app/services/ingestion.py`,
`license_service.py`, `repo_intelligence.py`, `git_service.py`,
`security.py`, `api/repositories.py`  
**Verified by:** `studio/backend/tests/test_acceptance.py`
(`test_single_repository_import`, `test_multiple_repository_import`,
`test_invalid_url_rejected`, `test_unknown_license_requires_owner_review`,
`test_file_filtering`, `test_secret_detection`, `test_duplicate_detection`,
`test_app_restart_persistence`)

## 1. Accepted sources

| Source | Conditions |
| --- | --- |
| Remote Git URL | `http` or `https`, resolvable public host, no embedded credentials, no fragment, non-empty repository path. |
| Local path / `file://` | Only when `allow_local_imports` is enabled **and** the resolved path is a directory inside `local_import_root` (default `studio/workspace/fixtures`) **and** contains `.git`. |

Explicitly rejected:

- empty input, > 2048 characters, whitespace or control characters;
- non-http(s) schemes other than a permitted local path;
- URLs with username/password;
- URL fragments;
- IPv6 literals, loopback, link-local, private, `.local`, `.internal`,
  `.localhost`, `.home.arpa` hosts, and hosts that do not resolve;
- local paths outside the fixture root, non-directories, or non-Git directories;
- a URL already present in the repository table (deduplicated by normalised
  stored URL).

Validation occurs twice: when the record is created and again inside the import
job, so a database edit cannot bypass it.

## 2. Import request flow

1. `POST /api/repositories/import` accepts `{"url": ..., "urls": [...]}`; the
   UI sends one entry or a parsed pasted list.
2. Each URL is validated, inserted as `pending`, and submitted as an
   `import_repository` job. Invalid entries fail individually without blocking
   valid ones.
3. Job steps:
   - `cloning` — shallow clone: `--depth 1 --single-branch --no-tags
     --no-recurse-submodules`.
   - `inspecting` — resolve branch, commit hash, commit date, working-tree size,
     tracked-file count; reject if the working tree exceeds
     `max_repository_mb`.
   - licence detection — see `REPOSITORY_LICENSING_POLICY.md`.
   - `processing` — classify/filter/scan/chunk tracked files (see
     `CODE_DATA_PROCESSING_SPECIFICATION.md`), write `samples.jsonl`, persist
     one `repository_files` row per inspected file.
   - final status:
     - `rejected` if no samples survived;
     - `licence_review` if samples exist but the licence is not approved;
     - `completed` if samples exist and the licence is approved.
4. `samples.jsonl` and licence text are written atomically/durably; metadata
   (commit, URL, path, line range, language, category, licence) is embedded in
   every sample.

## 3. Statuses

| Status | Meaning |
| --- | --- |
| `pending` | Queued or cancelled before processing. |
| `cloning` | Clone in progress. |
| `inspecting` | Metadata and licence detection. |
| `processing` | File filtering and sample extraction. |
| `licence_review` | Processed; licence requires an owner decision. |
| `completed` | Processed and licence approved. |
| `rejected` | Size limit exceeded or zero usable samples. |
| `failed` | Clone/job error; error text stored. |
| `excluded` flag | Owner excluded the repository from dataset builds; the flag is independent of status. |

## 4. Owner actions

| Action | Endpoint | Behaviour |
| --- | --- | --- |
| Approve/pending/reject licence | `POST /api/repositories/{id}/license` | Records decision, reference/note, timestamp. Approving without a written note is rejected. If pending/approved, processing status becomes `completed`; rejecting leaves it out of dataset eligibility. |
| Retry | `POST /api/repositories/{id}/retry` | Re-runs import (re-clones). |
| Reprocess | `POST /api/repositories/{id}/reprocess` | Reuses the existing clone if present; reclones if missing. Does not re-import the URL from scratch when the clone is intact. |
| Exclude | `POST /api/repositories/{id}/exclude` | Sets the exclusion flag; dataset builds refuse excluded repositories. |

All actions append events to `event_logs` and are visible in Logs and the
repository detail drawer.

## 5. Limits and safety

Defaults from `studio/config/studio.json`:

- repository working tree ≤ 300 MB;
- file ≤ 512 KB;
- ≤ 20,000 tracked files per repository;
- clone timeout 900 s;
- ≤ 2 concurrent jobs;
- minimum free disk 5 GB (checked for training safety, not import);
- sample length ≤ 4,000 characters (studio chunk size).

Git runs with an explicit argument list, `GIT_TERMINAL_PROMPT=0`,
`GIT_ASKPASS=echo`, `GCM_INTERACTIVE=never`, `GIT_CONFIG_NOSYSTEM=1`, a cleaned
environment, and a timeout. No repository setup script, package install, test
runner, or arbitrary shell command is executed.

## 6. Logs and observability

Each import emits structured events for queueing, clone, metadata inspection,
licence detection, filtering, completion, cancellation, rejection, and failure.
`GET /api/repositories/{id}/logs` returns the repository-scoped event stream.
The global `GET /api/logs` supports level, source, text search, and pagination.
Job records show parameters, result, error, progress, and timestamps and
survive restart (unfinished jobs become `interrupted`).

## 7. Verified behaviour

The acceptance suite imports local Git fixtures because network access is not
assumed. It verifies:

- a valid single import reaches `completed` with non-zero samples;
- multiple URLs import independently;
- an invalid URL is rejected with a 400 and no record is created;
- a repository without a licence lands in `licence_review`, cannot be used in a
  dataset, and becomes eligible only after an owner approval with a note;
- file decisions include accepted and rejected rows with explicit reasons;
- a planted secret causes file rejection with `secret_detected`;
- exact duplicate content is rejected with `exact_duplicate_of:<path>`;
- restart persistence retains repository state.
