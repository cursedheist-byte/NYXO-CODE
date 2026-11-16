# NYXO Training Integration

**Implementation:** `studio/backend/app/services/training_service.py`,
`checkpoint_service.py`, `evaluation_service.py`,
`api/training.py`, `api/checkpoints.py`, `api/evaluation.py`  
**Verified by:** `test_existing_model_integration`,
`test_training_config_validation`, `test_training_approval_gate`,
`test_gpu_and_hardware_monitoring`,
`test_checkpoint_saving_and_training_metrics`,
`test_checkpoint_recovery_and_resume`,
`test_evaluation_reporting`,
`test_checkpoint_promotion_requires_approved_evaluation` in
`studio/backend/tests/test_acceptance.py`

## 1. Reused NYXO-CODE components

| Area | Imported from |
| --- | --- |
| Tokenizer | `src.tokenizer.NyxoTokenizer`, `src.tokenizer.config.TokenizerConfig`, `src.tokenizer.trainer.train_from_texts` |
| Dataset manifest | `src.training.data.DatasetManifest`, `SourceRecord`, `LicenseRecord`, `manifest_hash` |
| Preprocessing/dedup/splits | `src.training.data.preprocess_jsonl`, `deduplicate_samples`, `split_samples`, `SplitAssignment`, `iter_prepared_samples` |
| Model | `src.model.DecoderOnlyTransformer`, `ModelConfig`, `generate_text`, `load_checkpoint` |
| Training | `src.training.run_training`, `src.training.config.Phase4TrainingConfig`, `resolve_device` |
| Checkpoints | `src.training.checkpointing.TrainingCheckpointManager`, `tokenizer_artifact_id` |

The Studio does not reimplement these; it validates inputs, records approvals,
runs them in background jobs, and exposes evidence.

## 2. Model and tokenizer policy

- Model configuration must be a JSON file inside the NYXO root, normally under
  `configs/model/` (default `configs/model/phase5a_5m.json`).
- The config is resolved against the selected tokenizer's actual vocab size and
  `<pad>` id, and is rejected if it cannot be resolved.
- Training initialises a fresh `DecoderOnlyTransformer` with random weights.
  Preflight explicitly reports `"initialization": "random"` and
  `"pretrained_weights": false`. No pretrained weights are downloaded or
  loaded.
- The tokenizer artifact defaults to
  `configs/tokenizer/phase2_byte_level_bpe_v0_1` and must exist. Candidate
  tokenizers are never activated automatically; using a candidate requires
  explicitly naming its artifact.

## 3. Objectives

| Objective | Behaviour |
| --- | --- |
| `causal_pretraining` | Causal next-token prediction over the approved dataset. |
| `coding_focused` | Causal prediction weighted toward included code categories. |
| `software_engineering_focused` | Causal prediction over code, tests, manifests, documentation. |
| `instruction_fine_tuning` | **Blocked:** repository code does not contain instruction/response pairs, so this objective cannot start from a repository dataset. |

## 4. Preflight

`POST /api/training/preflight` is read-only and never starts training. It
returns a complete configuration summary and a `config_hash`.

Checks and reported fields:

- dataset exists, artifacts exist, manifest and split load;
- dataset is `frozen` (default requirement);
- manifest source verification against the workspace;
- model config resolution and parameter count (estimated on CPU);
- tokenizer loads, vocab size, version, artifact id;
- `Phase4TrainingConfig` construction (unknown fields are rejected);
- device resolution;
- dataset max sample length ≤ model context;
- non-empty train and validation splits;
- split belongs to the manifest;
- batch/gradient-accumulation/epoch math → planned updates;
- optional resume compatibility (see §8);
- hardware safety (VRAM/RAM/disk thresholds);
- `errors`, `warnings`, `ready`, and `config_hash`.

The summary includes objective description, dataset provenance (licence records,
sources, manifest hash, owner reference), model config, tokenizer, training
config, plan, resume info, hardware snapshot, and approval requirement flags.

## 5. Approval gate

`POST /api/training/runs` requires:

```json
{
  "name": "...",
  "objective": "causal_pretraining",
  "dataset_id": "...",
  "model_config_path": "configs/model/phase5a_5m.json",
  "tokenizer_artifact": "...",
  "training": { "...Phase4TrainingConfig fields..." },
  "approved": true,
  "owner_approval_reference": "owner-...",
  "preflight_hash": "<from preflight>"
}
```

The backend:

1. rejects `approved != true`;
2. requires a non-empty owner reference;
3. recomputes preflight and refuses if it is not `ready`;
4. compares `preflight_hash` to the freshly computed `config_hash`; any change
   in dataset/manifest/split/model/tokenizer/training/resume inputs invalidates
   the approval and requires re-approval;
5. writes `TrainingRun` plus an `Approval(kind="training_start")` row;
6. submits a background `training` job.

Nothing in the Studio starts training automatically after import dataset
creation, after a tokenizer experiment, or by raising a resource limit.

## 6. Execution and telemetry

The job:

- loads the manifest, split, processed data, tokenizer, model config, and
  `Phase4TrainingConfig` from the approved record (not from mutable UI state);
- runs `run_training(..., should_stop=...)` in the configured device;
- writes NYXO metrics/events and checkpoints into
  `studio/workspace/runs/{run_id}`;
- periodically syncs `current_step`, `tokens_seen`, train/validation loss, and
  throughput into SQLite;
- updates job progress and message;
- registers and verifies produced `checkpoint_step_*.pt` files;
- records final status, stop reason, error, and telemetry.

Status mapping: NYXO `completed` → `completed`; `cancelled`/`interrupted` →
`stopped`; other values pass through. A stop initiated by the owner or by
resource safety records a reason.

`GET /api/training/runs/{id}/status` returns the run, planned updates, metrics
(read from `metrics.jsonl`), validation events, run summary, registered
checkpoints, a fresh hardware snapshot, and an ETA only when the run is running
with measured throughput; otherwise it returns an explicit “ETA unavailable”
note.

## 7. Resource monitoring and stop policy

`monitor.py` collects:

- GPU: name, utilization, VRAM total/used/free/percent, temperature via NVML,
  falling back to torch CUDA memory info;
- CPU: logical/physical cores, utilization, load average when available;
- RAM: total/used/available/percent and threshold;
- disk: workspace total/used/free and floor;
- safety: `safe` plus human-readable reasons.

Thresholds default to VRAM 94%, RAM 92%, minimum free disk 5 GB. During
training, `should_stop` polls on `monitor_interval_seconds` (default 2 s) and
stops with a reason when safety closes. The Studio never auto-increases model
size, batch size, context, or device memory in response to a stop.

## 8. Checkpoints and recovery

- Checkpoints are discovered from the run directory and registered with path,
  step, SHA-256, size, kind, verification state, and metadata (schema, model
  config, parameter count, tokenizer version/artifact/vocab, manifest,
  preprocessing version, split id, training config, state).
- `POST /api/checkpoints/{id}/verify` re-verifies integrity via
  `TrainingCheckpointManager.verify_integrity` and refreshes hashes.
- `GET /api/checkpoints/{id}/resume-info` returns the stored training config,
  dataset/tokenizer/model references, `resume_of`, and a compatibility note.
- Resume preflight compares the stored checkpoint metadata against the current
  model config, tokenizer version and artifact id, dataset manifest, preprocessing
  version, split id, and training config. Any mismatch produces an error and
  blocks the run.
- Protected checkpoints (`training.protected_checkpoints`, default
  `checkpoints/phase3_reference_model.pt`) are passed to the checkpoint manager
  and are never overwritten or deleted.
- `POST /api/checkpoints/{id}/promote` requires an owner reference **and** a
  completed evaluation with `owner_approved = true`. Promotion writes an
  `Approval(kind="checkpoint_promotion")` row. It does not overwrite model
  files.

## 9. Evaluation

Evaluation uses fixed fixture sets from `studio/eval/fixtures/*.jsonl`
(`core_v1` ships with 10 fixtures across nine categories).

- Checkpoint must be verified.
- Fixtures are validated for category, prompt, expected text, and fixture-set
  hash.
- A fresh model is constructed from checkpoint metadata and loaded via
  `load_checkpoint`.
- Per fixture: loss/perplexity on prompt+expected where context allows, greedy
  generation, exact/prefix match, and Python AST syntax validity where
  applicable.
- Unit-test pass rate is reported as `null` with an explicit reason: generated
  code is **not executed** because no isolated, resource-limited sandbox is
  implemented.
- A contamination check compares fixture text hashes against the training
  dataset's processed samples.
- Thresholds: loss must not exceed baseline × (1 + max regression, default
  2%) when a baseline exists; syntax rate must be ≥ 80%; exact match is
  reported but not a pass requirement.
- Approval requires completion **and** `thresholds.passed`. Approval cannot
  override failed measurements.
- Promotion is blocked until such an approval exists. Loss alone never
  promotes.

## 10. Verified smoke evidence (not production training)

A two-update CUDA run was executed against a small frozen dataset built from
local fixtures:

- model: 495.1K parameters, random initialisation, CUDA device;
- dataset splits 4/3/4, frozen with an owner reference;
- plan: 2 updates; completed step 2, train loss 5.5753, validation 5.7654,
  800 tokens, ~130 tokens/s;
- three periodic checkpoints registered and integrity-verified;
- an evaluation of the step-2 checkpoint completed with validation loss
  5.8080, exact match 0%, syntax 66.7% → thresholds not passed, approval
  correctly refused, promotion blocked, contamination clean.

This evidence demonstrates wiring and gates only. It is not a capability result
and is not production training.

## 11. Explicitly not done

- No production training, pretraining, or representative-data run.
- No pretrained weights downloaded or used.
- No automatic training after import or dataset build.
- No automatic tokenizer replacement or model-size increase.
- No automatic checkpoint promotion or deletion.
- No execution of generated code during evaluation.
- No public deployment.
