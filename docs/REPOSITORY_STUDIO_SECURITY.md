# Repository Studio Security

**Implementation:** `studio/backend/app/main.py`, `run.py`, `config.py`,
`services/security.py`, `git_service.py`, `events.py`, `api/settings.py`  
**Verified by:** URL validation tests, secret-detection test, log redaction
assertion, and manual inspection of bind/CORS behaviour.

## 1. Network exposure

- Default bind: `127.0.0.1:8000`.
- `run.py` rejects any host outside `{127.0.0.1, localhost, ::1}` unless the
  operator explicitly sets `NYXO_STUDIO_ALLOW_PUBLIC=1`.
- CORS allows only `http://127.0.0.1:5173` and `http://localhost:5173`, with
  credentials disabled.
- The Vite dev server binds `127.0.0.1:5173` with `strictPort`.
- The built frontend is served by the same loopback backend.
- There is no authentication layer because the intended threat model is a
  single owner on a local machine. Do not expose this server to a network; the
  public-bind override is a deliberate, unsupported escape hatch.

## 2. Input validation

### 2.1 Repository URLs

- only `http`/`https` (or a permitted local fixture path);
- max 2048 characters; no whitespace or control characters;
- no embedded username/password, no fragments;
- host must resolve and every resolved address must be globally routable;
- rejects loopback, private, link-local, IPv6 literal, `.local`, `.internal`,
  `.localhost`, `.home.arpa` hosts;
- repository path must be non-empty;
- names are sanitised to `[A-Za-z0-9._-]`, stripped, and truncated;
- duplicates by normalised URL are refused;
- at most 50 URLs per import request.

Re-validation happens inside the import job, so a tampered database record
cannot bypass the checks.

### 2.2 Local imports

Disabled by default. When enabled:

- path is resolved before checking;
- it must be a directory inside `local_import_root` (default
  `studio/workspace/fixtures`);
- it must contain `.git`;
- the resolved path is stored as `file://` for provenance.

There is no arbitrary filesystem path input anywhere in the UI. Repository,
dataset, run, and candidate identifiers are checked against 32-hex-character
patterns and resolved under the workspace with `relative_to` containment.

### 2.3 Settings

`PUT /api/settings` accepts only known dataclass fields; unknown fields are
rejected. Dataclass bounds are validated (`max_file_kb` 16–16384,
`max_repository_mb` 1–4096, concurrency 1–8, VRAM/RAM thresholds 50–100, and so
on). Paths, bind host, and bind port are read-only through the API; they require
editing the configuration file.

## 3. Command execution

- Git is invoked with explicit argument lists, never a shell string.
- No frontend endpoint accepts a command, executable, argument list, or
  arbitrary path.
- Clone flags: depth 1, single branch, no tags, no submodules.
- Environment hardening: `GIT_TERMINAL_PROMPT=0`, `GIT_ASKPASS=echo`,
  `GCM_INTERACTIVE=never`, `GIT_CONFIG_NOSYSTEM=1`, `LC_ALL=C`, and removal of
  `GIT_SSH_COMMAND` / `GIT_CONFIG_GLOBAL`.
- Git commands run with timeouts and sanitised error text.
- Imported repository setup scripts, hooks, package managers, build tools, and
  tests are never invoked. Imported code is parsed as UTF-8 text only.

## 4. Workspace containment

All artifacts are written under `settings.workspace_dir`:

- repository clones: `repos/{id}/repo`;
- samples: `repos/{id}/samples.jsonl`;
- licence copies: `licenses/{id}.txt`;
- datasets: `datasets/{id}`;
- run output: `runs/{id}`;
- tokenizer candidates: `tokenizer_candidates/{id}`;
- exports: inside the workspace before download.

Dataset builds verify that each repository sample file resolves inside the
workspace. Manifest source verification uses workspace-relative paths, and
the export endpoint resolves and confirms containment before returning a file.

## 5. Secrets and logging

Two independent controls:

1. **Scanner** — imported text is scanned for private keys, cloud tokens, API
   keys, bearer headers, credential-bearing connection strings, and generic
   secret assignments. A match rejects the file with
   `secret_detected:<types>`.
2. **Log redaction** — every event-log payload recursively replaces values
   whose key contains `password`, `passwd`, `secret`, `token`, `api_key`,
   `apikey`, `authorization`, `credential`, `credentials`, or `private_key`
   with `[redacted]`, and truncates long strings. The acceptance suite asserts
   that returned logs do not contain `password`.

Logs contain repository URLs, commit hashes, paths, statuses, counts, and
approval references — not environment variables, credentials, or file
contents. Git error output is truncated to 2,000 characters and newlines are
flattened. URLs with embedded credentials are rejected before any Git command.

## 6. Resource and abuse limits

- repository size, file size, file count, sample count, sample characters,
  context window, concurrent jobs, clone timeout, disk floor;
- import batch size 50;
- dataset language/category allowlists;
- evaluation fixtures capped at 200 and prompt/generation lengths bounded;
- tokenizer preview input capped at 20,000 characters;
- tokenizer candidates limited to 512–65,536 vocabulary;
- training requires an approved preflight and a frozen dataset.

## 7. Data at rest

- SQLite is local and unprotected at rest; filesystem permissions are the only
  boundary.
- Licence text copies and source samples are stored in the workspace.
- No Git credentials are stored. No credential fields exist in the schema.
- Checkpoints and datasets are stored locally, not uploaded.
- The Studio does not contact external services except Git clone of a validated
  public URL; tokenizer/model work is local.

## 8. Approval integrity

Approval references are recorded in `approvals` and on the subject rows.
Destructive or capability-changing actions require them:

- dataset freeze;
- training start (plus a matching preflight hash);
- evaluation approval (only when thresholds passed);
- checkpoint promotion (plus an approved evaluation);
- tokenizer candidate approval.

There is no automatic training, tokenizer replacement, checkpoint promotion,
checkpoint deletion, or model-size increase.

## 9. Known limitations

- No user authentication or CSRF protection; localhost-only design.
- No malware analysis of source text beyond binary/minified/generated checks.
- Secret patterns can miss unusual credentials and can false-positive; both
  outcomes reject the file.
- Git itself is trusted to the extent installed; no sandbox isolates the Git
  process.
- Evaluation does not execute code; it is therefore not exposed to code
  execution risk, but also cannot measure unit-test pass rate.
- No TLS (loopback only).
- The `NYXO_STUDIO_ALLOW_PUBLIC=1` override exists but would expose an
  unauthenticated application; it should not be used without an external
  security layer.
