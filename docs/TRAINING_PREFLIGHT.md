# NYXO-CODE Training Preflight

Date: 2026-11-05
Status: **Executed and completed.** The owner approved freezing corpus v2 and
the exact configuration below. Run `3e00f898b6fe4b3e9aa46aace844bb68` completed
4,905/4,905 updates in 12m23s with final train loss 2.7177 and validation loss
2.98196 (perplexity 19.726). The preflight below is preserved as the approved
record.

## 1. Proposed run

| Field | Value |
| --- | --- |
| Run name | `phase6-corpus-v2-5m-1ep` |
| Objective | `causal_pretraining` |
| Dataset | `nyxo-code-coding-corpus-v2` (`9510e2bbd569455f800192021b8b498e`) |
| Model | `configs/model/phase5a_5m.json` (unchanged architecture) |
| Parameters | 4,935,680 total; 4,804,608 non-embedding |
| Tokenizer | `configs/tokenizer/phase2_byte_level_bpe_v0_1` (vocab 512, unchanged) |
| Initialization | Random, seed 5050; no pretrained weights |
| Epochs | 1 |
| Batch size | 16 |
| Gradient accumulation | 2 (effective batch 32 samples) |
| Learning rate | 3e-4 |
| Weight decay | 0.01 |
| Gradient clipping | 1.0 |
| Scheduler | Linear decay over planned updates |
| Warmup | 200 updates |
| Sequence limit | 256 tokens |
| Precision | FP32 |
| Device | CUDA (RTX 5070 12,227 MiB) |
| Seed | 5050 |
| Checkpoints | Every 250 updates, keep last 3, new run directory |
| Resume | Supported from the last valid checkpoint |

Exact request:

```json
{
  "name": "phase6-corpus-v2-5m-1ep",
  "objective": "causal_pretraining",
  "dataset_id": "9510e2bbd569455f800192021b8b498e",
  "model_config_path": "configs/model/phase5a_5m.json",
  "tokenizer_artifact": "configs/tokenizer/phase2_byte_level_bpe_v0_1",
  "training": {
    "epochs": 1,
    "batch_size": 16,
    "gradient_accumulation_steps": 2,
    "learning_rate": 0.0003,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "seed": 5050,
    "device": "cuda",
    "checkpoint_interval_steps": 250,
    "keep_last_checkpoints": 3,
    "scheduler": "linear",
    "warmup_steps": 200,
    "terminal_logging": true
  },
  "resume_from": null
}
```

Studio preflight hash: `e7ff3d1c1d35d08a8e6a91758a7a088a31c0e21c6f63b92ff5fc5b5ba64f441a`
(saved response: `docs/training_preflight_result.json`).

Changing any field above changes the hash and requires a fresh preflight and a
fresh approval.

## 2. Dataset evidence

| Metric | Value |
| --- | ---: |
| Records | 196,200 |
| Tokens (active tokenizer) | 32,327,742 |
| Train | 156,960 records / 26,153,642 tokens |
| Validation | 19,620 records / 3,081,230 tokens |
| Test | 19,620 records / 3,092,870 tokens |
| Split mode | `source` (whole repositories) |
| Sources | 60, each in exactly one split |
| Sources per split | train 24, validation 18, test 18 |
| Max sample length | 256 tokens |
| Evaluation contamination | 0 |

Independent read-only validation (`scripts/validate_dataset_preflight.py`,
output `docs/preflight_validation.json`):

- 196,200 JSONL records; split assignment declares and observes exactly
  156,960 / 19,620 / 19,620.
- Every sample ID appears in the split assignment; no duplicate IDs.
- Whole-source isolation applied, zero sources appearing in more than one split.
- First three batches of each split tokenize to lengths ≤ 237, all token IDs
  inside vocab 512, tokenizer round-trip 20/20 exact.
- **0 optimizer steps were executed** during validation.

Dataset content hash: `7a9d53f2672c18c3063bb61e8bb5fea044f843ea5eedcc23d1a8e5249382e865`
Manifest ID: `c0fc8ddc1e2f487fa1e0519e802456b1`
Manifest hash: `7049eed07c6fdc379b75c05527f9bae556691d2b723ea4ef5303160cd9f7677f`
Split ID: `16da5d8546f0b37ce62f`

Composition (full detail in `docs/CODING_CORPUS_QUALITY_REPORT.md`):
testing/debugging 78,281 (39.9%), code pretraining 60,195 (30.7%), documentation
49,783 (25.4%), software engineering 7,941 (4.0%), instruction 0.

Known limitation: the 256-token context under the active 512-token tokenizer
rejects 2,121,993 of 2,331,339 extracted candidates (91.0%). The run therefore
trains on 32.3M tokens, not the 259M-token pre-filter estimate. This is a
consequence of the unchanged architecture and tokenizer, not a hidden failure.

## 3. Training plan and measured resource estimates

| Item | Estimate |
| --- | ---: |
| Batches per epoch | 9,810 |
| Optimizer updates | 4,905 |
| Train tokens per epoch | 26,153,642 |
| Measured batch-16 fwd/bwd | 0.0468 s, 87,465 tok/s |
| Compute-only duration | ~460 s (7.7 min) |
| End-to-end incl. tokenization, validation, checkpoints | **~10–20 min** |
| Peak GPU allocated at batch 16 | 744 MB (803 MB reserved) |
| GPU headroom on 12,227 MiB card | >11 GB |
| Checkpoint size | ~59 MB each; ~180 MB for the retained three |
| Free disk at preflight | 26.14 GB (floor 5 GB) |
| System RAM | 24.5 GB total, 8.85 GB available; streaming loader |

Measurements: `docs/training_benchmark_vocab512.json` (synthetic random tokens,
forward + backward only, no optimizer step, no dataset, no checkpoint). A
hypothetical 8,192-vocab variant was also measured for planning only:
`docs/training_benchmark_vocab8192.json` (6,901,760 params; batch 16: 1.26 GB,
100,901 tok/s). It is **not part of this proposal**.

Resource safety: Studio's monitor stops the run if VRAM ≥ 94%, RAM ≥ 92%, or
free disk < 5 GB. At the measured footprint these thresholds are far away.

## 4. Checkpoints, resume, and preservation

- Run directory: a new `studio/workspace/runs/<run_id>`; no existing directory
  is reused or cleaned.
- Every checkpoint is written atomically by `TrainingCheckpointManager` and
  verified on load; the Phase 3 reference checkpoint is protected.
- Retention keeps the last three checkpoints of this new run only. No existing
  checkpoint, dataset, tokenizer, or cloned repository is touched or deleted.
- If the host stalls, the job watchdog marks the run failed; the last valid
  checkpoint remains resumable with identical config and data hashes.
- Cancel is cooperative and persists a checkpoint before stopping.

## 5. Evaluation protocol (after training only)

1. **Split losses** — teacher-forced loss and perplexity on all 19,620
   validation records, and once on the 19,620 test records. Test is reported
   once, not used for tuning.
2. **Continuity baseline** — the existing synthetic evaluation harness
   (`configs/evaluation/phase5b_synthetic_tasks.jsonl`, 9 tasks) reports exact
   match and Python syntax rate for direct comparison with the recorded
   baseline (exact match 0%, syntax 11.1%).
3. **Syntax only, no execution** — Python syntax is checked with `ast.parse` on
   prompt + completion. Generated or imported code is **never executed**.
4. **Test-pass** — not implemented and not authorized. The repository has no
   isolated, resource-limited execution sandbox; the evaluation service records
   that generated code is not executed. Adding one requires a separate security
   review and owner approval.
5. **Gates** — hard failure: non-finite loss, checkpoint-integrity failure,
   resource safety stop, or data-hash mismatch. Reporting gates, not automatic
   promotion: validation loss below the uniform baseline `ln(512) = 6.238`,
   syntax rate compared with 11.1%, and exact match compared with 0%. No
   checkpoint is promoted, deleted, or registered as production automatically.

## 6. Security and safety invariants

- Training runs on `127.0.0.1` only; no arbitrary shell, filesystem paths, or
  repository code execution is introduced.
- No imported repository setup script, package install, or test suite is run.
- No pretrained weights, external dataset download, tokenizer replacement, or
  architecture change.
- No automatic training start, checkpoint promotion/deletion, or dataset
  deletion.
- Environment variables and credentials are not logged.

## 7. Remaining gates before a run can start

1. **Owner explicitly approves this exact configuration and hash**
   (`e7ff3d1c…f441a`), including the 32.3M-token scope and the 91% context
   rejection limitation.
2. **Owner approves freezing `nyxo-code-coding-corpus-v2`.** Freezing is
   intentionally not automatic. It is the only error returned by Studio's
   read-only preflight:

   > Dataset nyxo-code-coding-corpus-v2 is 'ready'; training requires a frozen dataset

3. After both approvals: freeze via `POST /api/datasets/{id}/freeze` with the
   owner reference, re-run preflight to confirm `ready: true` and the same
   hash, then create the run with `approved: true` and
   `owner_approval_reference`.

No training step, freeze, tokenizer change, or checkpoint promotion has been
performed. The mission stops here.

## 8. Deferred tokenizer decision

`docs/PRODUCTION_TOKENIZER_COMPARISON.md` shows 8,192 vocab at 2.263×
compression, 98.6% of samples within 256 tokens, and 6,901,760 parameters for
the same architecture. That is evidence for a **future, separately approved**
tokenizer experiment. The active tokenizer is not replaced here. Research
candidate artifacts are isolated under
`studio/workspace/tokenizer_research/candidates/`; none is a production
replacement.
