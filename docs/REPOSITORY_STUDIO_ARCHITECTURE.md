# NYXO Repository Training Studio — Architecture

**Status:** implemented and verified locally (2026-11-04)  
**Scope:** a localhost-only control surface around NYXO-CODE's existing tokenizer,
model, dataset, training, checkpoint, and evaluation code. It is not a public
service, not a coding agent, and not a source of artificial capability claims.

## 1. Purpose

The Studio lets the owner move through one traceable pipeline:

1. import a repository (single, bulk, or pasted list);
2. detect its licence and require review when detection is not on the
   permissive allowlist;
3. filter, classify, scan, deduplicate, and chunk the tracked text files;
4. build a versioned, licence-aware dataset with immutable splits and
   provenance;
5. inspect the existing tokenizer and measure dataset context lengths;
6. configure and preflight training against the real NYXO model/tokenizer code;
7. start training only after explicit owner approval of the exact preflight
   configuration;
8. monitor hardware, metrics, throughput, and ETA;
9. verify, resume from, and (only after an owner-approved passing evaluation)
   promote checkpoints;
10. run fixed-fixture evaluations and inspect results without auto-promotion.

Every stage records its evidence in SQLite, structured event logs, and on-disk
artifacts under the studio workspace.

## 2. Deployment shape

```
Browser (owner)
  │  http://127.0.0.1:5173  (Vite dev server)
  ▼
React 18 + TypeScript + Tailwind UI
  │  /api/* proxied to 127.0.0.1:8000
  ▼
FastAPI application (uvicorn, loopback only)
  ├── SQLAlchemy 2.x → SQLite (WAL) at studio/workspace/studio.db
  ├── ThreadPoolExecutor job runner (cooperative cancellation)
  ├── Safe Git CLI (explicit argument lists)
  └── NYXO-CODE imports
        ├── src.tokenizer.NyxoTokenizer
        ├── src.training.data (manifest, preprocessing, splits, dedup)
        ├── src.model (DecoderOnlyTransformer, ModelConfig, generate_text)
        ├── src.training (Phase4TrainingConfig, run_training)
        └── src.training.checkpointing.TrainingCheckpointManager
```

`studio/backend/run.py` refuses to bind a non-loopback host unless the operator
sets `NYXO_STUDIO_ALLOW_PUBLIC=1`. The default configuration binds
`127.0.0.1:8000`.

For development the backend serves the API and the Vite dev server serves the
UI. For a built deployment, `studio/frontend/dist` is mounted at `/` by
`studio/backend/app/main.py` when present, so the backend alone can serve the
compiled UI.

## 3. Repository layout

```
studio/
├── backend/
│   ├── app/
│   │   ├── main.py               FastAPI app, CORS, static mount, health
│   │   ├── config.py             dataclass settings, validation, persistence
│   │   ├── db.py                 engine/session/init
│   │   ├── models.py             SQLAlchemy tables
│   │   ├── api/                  one router per domain
│   │   └── services/             domain logic and job functions
│   ├── tests/                    acceptance suite + fixtures
│   └── run.py                    loopback launcher
├── config/studio.json            persisted settings
├── eval/fixtures/core_v1.jsonl   fixed evaluation fixtures
├── frontend/                     React app (10 pages)
└── workspace/                    repos, datasets, runs, licences, candidates
```

## 4. Backend modules

| Module | Responsibility |
| --- | --- |
| `config.py` | Frozen dataclasses for limits, processing, training, evaluation; load/save `studio.json`; environment overrides (`NYXO_ROOT`, `NYXO_STUDIO_WORKSPACE`, `NYXO_STUDIO_ALLOW_LOCAL_IMPORTS`, `NYXO_STUDIO_CONFIG`). |
| `db.py` | SQLite engine, WAL mode, session factory, schema creation. |
| `models.py` | `Repository`, `RepositoryFile`, `Job`, `EventLog`, `Dataset`, `TrainingRun`, `Checkpoint`, `Evaluation`, `CandidateTokenizer`, `Approval`, `AppState`. |
| `services/security.py` | URL validation, host/private-network rejection, path containment, secret scanning, binary/minified/generated detection. |
| `services/git_service.py` | Clone, metadata, tracked-file listing, sanitised environment, timeouts. |
| `services/license_service.py` | Licence file discovery, SPDX normalisation, allowlist/pending/review classification, stored copy + SHA-256. |
| `services/repo_intelligence.py` | Language/type/category classification, filtering with reasons, exact/near duplicates, chunking, sample JSONL. |
| `services/ingestion.py` | Import/reprocess jobs and repository status transitions. |
| `services/dataset_service.py` | Dataset builds on Phase 4 components, manifests, splits, statistics, freeze, comparison, export. |
| `services/similarity.py` | MinHash signatures, band hashes, similarity. |
| `services/tokenizer_service.py` | Active tokenizer profile, preview, dataset token report, candidate experiments. |
| `services/training_service.py` | Preflight, config hash, approval gate, run execution, telemetry, stop. |
| `services/checkpoint_service.py` | Discovery, integrity verification, resume metadata, promotion gate. |
| `services/evaluation_service.py` | Fixed-fixture evaluation, thresholds, contamination check, owner approval. |
| `services/monitor.py` | NVML/torch GPU data, CPU, RAM, disk, safety thresholds. |
| `services/jobs.py` | Persistent jobs with progress, cancellation, stale-job recovery. |
| `services/events.py` | Structured event logging with secret redaction. |

## 5. Data model

Key relationships:

- `Repository` 1→N `RepositoryFile` (one decision row per inspected tracked file).
- `Dataset` stores its config, licence manifest, statistics, content hash, and
  artifact paths; each dataset build is a new row.
- `TrainingRun` points at a frozen dataset, model config, tokenizer artifact,
  approval reference, config hash, and optional resume checkpoint.
- `Checkpoint` belongs to a run, stores SHA-256, verification state, and
  metadata; promotion is a separate boolean gated by evaluation approval.
- `Evaluation` belongs to a checkpoint, stores fixture set, results,
  thresholds, baseline delta, contamination report, and owner approval.
- `Approval` records every owner gate (`training_start`, `evaluation`,
  `checkpoint_promotion`, `tokenizer_candidate`) with a reference and note.
- `Job` and `EventLog` make background work and decisions inspectable after a
  restart.

## 6. Job model

All long operations run through one cooperative `ThreadPoolExecutor`:

```
queued → running → completed
                 ↘ failed
                 ↘ cancelled
queued → cancelled (before start)
queued/running → interrupted (server restart)
```

`JobContext.progress()` persists percent and message, checks the cancel event,
and appends an event log line. Cancellation is cooperative: import, dataset
build, tokenizer experiments, training, and evaluation check it at bounded
intervals. Training also receives `should_stop`, which polls hardware safety
thresholds on the configured monitor interval.

At startup, `mark_stale_jobs()` converts unfinished jobs to `interrupted` so the
UI never shows a dead job as running.

## 7. HTTP surface

All routes are under `/api`; the frontend never supplies shell commands or
filesystem paths.

| Domain | Endpoints |
| --- | --- |
| Overview | `GET /api/overview` |
| Health | `GET /api/health` |
| Repositories | `GET/POST /api/repositories`, `POST /api/repositories/import`, `GET /api/repositories/{id}`, `GET .../files`, `GET .../logs`, `POST .../license`, `POST .../exclude`, `POST .../retry`, `POST .../reprocess` |
| Datasets | `GET/POST /api/datasets`, `GET /api/datasets/compare`, `GET /api/datasets/{id}`, `GET .../records`, `GET .../rejections`, `POST .../freeze`, `GET .../export` |
| Tokenizer | `GET /api/tokenizer`, `POST /api/tokenizer/preview`, `GET /api/tokenizer/dataset/{id}`, `GET/POST /api/tokenizer/candidates`, `GET /api/tokenizer/candidates/{id}`, `POST .../approve` |
| Training | `GET /api/training/models`, `GET .../objectives`, `GET .../hardware`, `POST .../preflight`, `POST /runs`, `GET /runs`, `GET /runs/{id}`, `GET /runs/{id}/status`, `POST /runs/{id}/stop` |
| Evaluation | `GET /api/evaluation`, `POST /api/evaluation`, `GET /fixtures`, `GET /categories`, `GET /{id}`, `POST /{id}/approve` |
| Checkpoints | `GET /api/checkpoints`, `GET /{id}`, `POST /{id}/verify`, `GET /{id}/resume-info`, `POST /{id}/promote`, `GET /hardware`, `GET /history` |
| Logs/Jobs | `GET /api/logs`, `GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel` |
| Settings | `GET/PUT /api/settings` |

## 8. Frontend

React 18, TypeScript 5.5, Vite 5, Tailwind 3, HashRouter. Ten sections:

Overview, Repositories, Data Processing, Datasets, Tokenizer, Training,
Evaluation, Checkpoints, Logs, Settings.

Pages poll read endpoints (2–5 s while work is active), render backend state
only, and never invent metrics. Long forms (training, evaluation, imports) show
explicit approval references and gate controls.

## 9. Workspace artifacts

```
studio/workspace/
├── studio.db
├── repos/{repo_id}/repo/…            validated shallow clone
├── repos/{repo_id}/samples.jsonl     chunked samples with provenance metadata
├── licenses/{repo_id}.txt            stored licence text + SHA-256 in DB
├── datasets/{dataset_id}/
│   ├── manifest.json                 Phase 4 dataset manifest
│   ├── license_manifest.json
│   ├── raw/combined.jsonl
│   ├── processed_all.jsonl
│   ├── deduplicated.jsonl
│   ├── split_assignment.json         immutable split
│   ├── duplicate_report.json
│   ├── rejection_report.json
│   ├── preprocessing_report.json
│   ├── statistics.json
│   └── dataset.json
├── runs/{run_id}/                    NYXO run dir: metrics, events, checkpoints
├── tokenizer_candidates/{id}/        experimental tokenizer artifacts
├── fixtures/                         local fixture repos (local imports only)
└── inbox/                            reserved, not used for imports
```

## 10. Architectural decisions

- **Local-only by default.** Loopback bind, loopback CORS origins; public bind
  requires a deliberate environment override.
- **Approval gates are data, not UI state.** Training, dataset freeze,
  evaluation approval, checkpoint promotion, and tokenizer candidate approval
  all require a reference and write an `Approval` row.
- **The tokenizer is never auto-replaced.** Candidate experiments are stored
  separately and require an explicit owner reference; activation is manual.
- **No imported code is executed.** Repositories are parsed as data; no setup
  scripts, package installs, or test runners are invoked.
- **Reuse over reimplementation.** Dataset manifests, preprocessing,
  deduplication, splits, training, and checkpointing come from NYXO-CODE rather
  than parallel implementations.
- **Rejections are recorded.** File and sample decisions carry a reason and are
  surfaced in Data Processing and dataset rejection reports.
