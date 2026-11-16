# Interruption Recovery Report

**Recovery dates:** 2026-11-05 (batch-2 host shutdown, then later mission resume)
**Project:** NYXO-CODE — Repository Training Studio
**Status:** Recovery complete; mission stopped at the training preflight.

## 1. Recovery audit method

State was reconstructed from the SQLite Studio database, per-repository
`samples.jsonl` artifacts, `git rev-parse` against pinned commits, job rows,
workspace logs, and the dataset/checkpoint/tokenizer directories. No artifact
was deleted, reset, or overwritten during recovery. Every interrupted clone was
verified before reuse, and no interrupted job was marked complete without a
verified output.

## 2. Incident A — host shutdown during acquisition batch 2

At shutdown, next.js and TypeScript were `processing` with verified clones but
zero samples; node, axios and tailwindcss were still `pending`. The backend and
built frontend server were not running.

Recovery actions:

1. Verified both interrupted shallow clones: valid `.git`, HEAD matching the
   database commit (`d51a84ec…` and `e1a9b0b8…`), clean working tree.
2. Restarted the existing backend from the project virtual environment on
   `127.0.0.1:8000`; health check `ok`, HTTP 200 at `/`. No duplicate server and
   no port change; the built frontend under `studio/frontend/dist` was reused.
3. Let Studio's `recover_interrupted_imports` requeue the five unfinished
   repositories. Verified clones were reused; extraction restarted from the
   pinned commit and wrote fresh `samples.jsonl` files.
4. Confirmed all preserved datasets (`88ad4cc0…` E2E frozen, `8b010a9d…` V1
   ready, `924a217b…` V1 frozen), checkpoints, and the 512-vocab tokenizer were
   untouched.

## 3. Incident B — interrupted acquisition batches and dataset jobs

After batch 2, acquisition resumed in controlled batches. Two jobs stalled when
the host suspended; Studio's watchdog marked them `failed` rather than
`completed`. Explicit owner retries reused the already verified clones:

- TypeScript — completed on retry, 236,227 samples.
- rea — completed on retry, 143,045 samples.

No output from a failed attempt was reused as if complete. A separate stall
affected the ruff import earlier in the acquisition; the fix was
`git -c core.longpaths=true`, after which it completed with 148,796 samples.

An accidental duplicate corpus build created two datasets. The earlier job was
cancelled through `POST /api/jobs/{id}/cancel`; its dataset was marked failed
with an explicit supersession note. The later completed build (v2) was kept;
there is one authoritative corpus for the mission.

## 4. Verified state at final recovery

| Area | Verified state |
|---|---|
| Studio | Running on `127.0.0.1:8000`, single instance; frontend served at `/` |
| Queue | Drained; no running import/dataset/tokenizer/training/evaluation job |
| Repositories | 60/60 selected `completed`; 61/61 completed remote clones passed HEAD and sample checks |
| Licences | 81 approved, 2 pending (CPython PSF, mypy), 2 excluded (Git GPL-2.0, TheAlgorithms/JavaScript GPL-3.0) |
| Dataset | `nyxo-code-coding-corpus-v2` = `9510e2bb…`, `ready`, 196,200 records / 32,327,742 tokens |
| Splits | 156,960 / 19,620 / 19,620; `mode=source`; 60 sources, each in exactly one split |
| Tokenizer | Active 512 artifact unchanged; comparison complete; no replacement |
| Checkpoints | Historical Phase 3 and Phase 5A checkpoints preserved byte-for-byte |
| Training | No training run started; only read-only preflight and synthetic benchmarks |

## 5. What was not repeated

- No completed clone was re-downloaded.
- No accepted file or sample was regenerated for a repository that already
  matched its pinned commit, except the failed TypeScript/rea processing, which
  restarted from the verified clone by design.
- No historical dataset, checkpoint, tokenizer, or clone was deleted or
  overwritten.
- No job whose output could not be verified was marked completed.

## 6. Remaining risks

- The host can suspend mid-job. The watchdog and restart recovery are verified,
  but wall-clock estimates remain uncertain.
- Failed repos require explicit retry; this is intentional to avoid loops.
- corpus v2 is not frozen, so it is still mutable until owner approval.

## 7. Mission close-out

All acquisition, licence, corpus, split, tokenizer and preflight work is
complete. The only remaining actions require explicit owner approval:
freezing corpus v2 and starting the exact run in
`docs/TRAINING_PREFLIGHT.md`. No training, freeze, tokenizer replacement, or
checkpoint promotion was performed during recovery.
