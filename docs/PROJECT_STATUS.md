# NYXO-CODE Project Status

**Status date:** 2026-11-06  
**Current stage:** Phase 7 — Cycle 2 evaluated, strategy audit complete, Cycle 3 plan awaiting owner approval  
**Overall state:** Cycle 2 built the measured 8K tokenizer, pretrained a fresh
6,901,760-parameter model on corpus v2 for one epoch, and fine-tuned it with
prompt tokens masked out of the loss on 9,634 noise-filtered instruction
examples plus 4,000 replay sequences. On the 31 instruction tasks that are
identical across cycles, substantive responses rose 38.7% → 54.8% and contract
compliance 64.5% → 74.2% versus Cycle 1. On the identical 25-task regression
suite, however, non-empty completions fell 100% → 40%. The completed strategy
audit (`docs/PHASE_7_STRATEGY_AUDIT.md`) attributes this to two data defects,
not to the training order: every fixed-size corpus fragment was terminated with
EOS (32.8% end mid-line), and 98.6% of SFT responses are a single line with
64.6% of Python completions losing indentation. A first-token probe shows
immediate EOS rising 8.0% → 20.0% between the 512 and 8K pretrain checkpoints
and two extra pretraining epochs not changing it (20.0% → 20.0%). Exact match
remains 0/54 and 0/25, syntax remains 0/5 checkable, and no sandbox exists. No
checkpoint was promoted and the frozen baseline is unchanged.

## Completed through Phase 5B

- Created the NYXO-CODE project root at `C:\Users\Antplay\NYXO-CODE`.
- Created the requested expandable directory structure.
- Created the master project specification.
- Documented the proposed system architecture and model/agent separation.
- Documented the approval-gated development roadmap.
- Recorded hardware observations, unknowns, and compute feasibility constraints.
- Defined the benchmark-driven evaluation strategy.
- Defined dataset licensing, provenance, quality, privacy, and contamination
  controls.
- Created a decision log that distinguishes adopted requirements from proposals
  awaiting owner approval.
- Created future coding-agent operating rules.
- Added a dependency proposal without installing dependencies.
- Added ignore rules for large datasets, checkpoints, secrets, and generated
  outputs.
- Left licensing undecided and documented that state.
- Completed the Phase 1 hardware and software compatibility audit.
- Verified the NVIDIA RTX 5070, approximately 11.94 GiB VRAM, Blackwell
  architecture, compute capability 12.0, and working direct driver APIs.
- Created a Python 3.12.10 project virtual environment at `.venv/`.
- Installed only the pinned Phase 2 tokenizer/test dependencies into `.venv/`.
- Created the original 28-record tokenizer validation fixture.
- Compared Byte-Level BPE, Byte-Level BPE with fallback flag, and Unigram
  Metaspace candidates.
- Implemented the modular tokenizer subsystem, training scripts, serialization,
  special-token namespace, and evaluation metrics.
- Created and evaluated a versioned Byte-Level BPE fixture artifact.
- Added Phase 2 research, specification, evaluation, and completion documents.
- Initialized the local Git repository without committing or configuring a
  remote.
- Completed the Phase 3 hardware/backend audit.
- Installed PyTorch 2.11.0 with the official CUDA 12.8 wheel in `.venv/`.
- Verified PyTorch CUDA execution on the RTX 5070.
- Implemented the tiny decoder-only Transformer reference model.
- Integrated the existing tokenizer without changing its artifact or IDs.
- Implemented causal attention, embeddings, decoder blocks, training, generation,
  evaluation, and checkpoint compatibility validation.
- Completed a 12-epoch synthetic CUDA smoke training run.
- Added 29 model tests and Phase 3 architecture/implementation documentation.
- Implemented Phase 4 provenance manifests, license/privacy validation, and source hashing.
- Implemented deterministic UTF-8 JSONL preprocessing with code/Unicode preservation.
- Implemented exact and near-duplicate reports and duplicate-aware immutable splits.
- Implemented incremental processed-data and tokenizer-backed batch readers.
- Implemented gradient accumulation, scheduler state, streaming validation, and resume cursors.
- Implemented atomic hashed checkpoints with optimizer, scheduler, RNG, and dataset metadata.
- Implemented telemetry, failed-run records, storage reporting, and synthetic end-to-end tests.
- Verified the current model/tokenizer baseline and live resource measurements.
- Added analytical 1M–1B candidate configurations with labeled memory/compute estimates.
- Compared requested 8K/16K/24K/32K Byte-Level BPE sizes on the approved fixture without replacing the tokenizer.
- Documented architecture alternatives, coding-data strategy, training objectives, evaluation, compute, storage, and pilot gates.
- Recorded a reproducible baseline CUDA feasibility probe; no scaling candidate was trained.
- Built the 4,935,680-parameter Phase 5A model with an independent seed.
- Completed CUDA forward/backward measurements and a six-update synthetic smoke run.
- Verified Phase 5A checkpoint recovery with exact final model-tensor agreement.
- Compared Phase 3 and Phase 5A on the identical synthetic validation split.
- Implemented versioned coding-task records with optional code, explanation,
  multi-turn, multi-file, requirement, and evaluation-only fields.
- Added coding-specific provenance, quality, secret/PII, syntax, duplicate, and
  near-duplicate validation without rewriting source content.
- Added test-only evaluation task validation, leakage checks, reproducible
  continuation scoring, and an honest 5M baseline record.
- Added analytical storage scenarios without acquiring data.
- Built the owner-commissioned local NYXO Repository Training Studio
  (`studio/`) with ten UI sections, a loopback-only FastAPI backend, SQLite
  persistence, and background jobs.
- Implemented validated repository import (single/bulk/pasted), licence
  detection and mandatory owner review, file-level filtering with recorded
  reasons, secret scanning, exact/near duplicate detection, and chunked
  provenance-carrying samples.
- Implemented versioned dataset builds on the Phase 4 manifest,
  preprocessing, deduplication, and split code, including evaluation-fixture
  contamination exclusion and immutable owner-frozen versions.
- Implemented tokenizer inspection, dataset token/context measurement, and
  isolated 8K/16K/24K/32K-style candidate experiments without replacing the
  active tokenizer.
- Implemented training preflight with a complete configuration summary, config
  hash, frozen-dataset requirement, random initialisation, explicit owner
  approval, live hardware/metrics/ETA reporting, and cooperative stop.
- Implemented checkpoint discovery, integrity verification, resume
  compatibility checks, and promotion gated on an owner-approved passing
  evaluation.
- Implemented fixed-fixture evaluation with per-category results, baseline
  deltas, contamination checks, explicit thresholds, and refusal to approve
  failed results. Unit-test pass rate is honestly reported as unmeasured
  because no execution sandbox exists.
- Verified the Studio with 28 acceptance tests, the existing 73-test NYXO
  suite, a successful frontend production build, and a live UI walkthrough on
  local fixtures. No production training was started.
- Screened 85 repository candidates: 81 permissive/approved, 2 pending
  (CPython PSF, mypy), 2 excluded (Git GPL-2.0, TheAlgorithms/JavaScript
  GPL-3.0); `build-your-own-x` excluded for missing licence evidence.
- Selected and acquired 60 repositories (54 new + 6 reused), pinned commits,
  with 60/60 verified `completed`; ripgrep was manually approved after the
  detector failed, with recorded licence evidence.
- Built `nyxo-code-coding-corpus-v2`: 196,200 records / 32,327,742 tokens,
  exact 156,960 / 19,620 / 19,620 splits, whole-repository isolation
  (`mode=source`, 60 sources each in one split), zero evaluation contamination.
- Documented the 91.0% context-driven rejection (2,121,993 of 2,331,339
  candidates) and all ingestion/dedup rejections.
- Compared 8,192 / 16,384 / 24,576 / 32,768 tokenizers against the active 512
  artifact on 67,322 train / 3,689 eval samples; no tokenizer was replaced.
- Measured synthetic batch-16 forward/backward at 0.0468 s and 744 MB, and
  validated dataset batches/splits/tokenizer without an optimizer step.
- Wrote `docs/TRAINING_PREFLIGHT.md` with the exact proposed run, config hash,
  evaluation protocol, resource estimate and approval gates.
- On explicit owner approval, froze corpus v2 and completed
  `phase6-corpus-v2-5m-1ep` (run `3e00f898…`, job `0f592115…`): 4,905/4,905
  updates, 26,153,642 tokens, 12m23s, final train loss 2.7177, validation loss
  2.98196 (perplexity 19.726). Three final checkpoints verified; no checkpoint
  was promoted.
- Evaluated `checkpoint_step_00004905.pt` on the independent held-out test split
  and 13 original synthetic probes (25 tasks total): 0/25 exact matches, 0/12
  parseable substantive Python/JavaScript completions, 0/25 harness passes.
  Test loss 2.685737 (perplexity 14.669); outputs dominated by degenerate token
  loops. TypeScript syntax and unit-test pass rate remain unmeasured.
- Reproduced historical `core_v1` and phase5b fixture results exactly with the
  existing harness; no generated code was executed and the checkpoint SHA-256
  was unchanged.
- Completed the Phase 7 root-cause audit (`docs/PHASE_7_FAILURE_AUDIT.md`):
  no instruction data, 91% context rejection, mid-block fragments, BOS mismatch,
  test-heavy corpus, greedy repetition, no functional evaluation.
- Built `nyxo-code-instruct-v1` from the train split only: 8,000 examples
  (6,964 train / 1,036 validation), kinds completion 5,613 / debugging 1,966 /
  explanation 421, Python/JavaScript/TypeScript, with per-record provenance
  (`source_derived` 6,034, `synthetic_bug` 1,966) and a manifest.
- Added optional BOS prompting and repetition penalty to generation with
  defaults preserving historical reproducibility.
- Ran the owner-authorized Cycle 1 fine-tune `phase7-cycle1-instruct-d949013b0b39`:
  1,124/1,124 steps, 7,337,420 tokens, 90.4 s, peak VRAM 1,380.2 MB,
  instruction validation loss 2.660161 → 1.151826.
- Evaluated Cycle 1 on 54 held-out instruction tasks (test-split sources) plus
  the published 25-task regression suite: instruction-format compliance
  18.5% → 68.5% (improved decoding) / 74.1% (legacy), response-token accuracy
  32.4% → 54.4%, degenerate instruction output 7.4% → 0%, exact match still
  0/54 and 0/25, syntax still 0/5 checkable.
- Verified the baseline checkpoint SHA-256 was unchanged and retained every
  Cycle 1 checkpoint instead of overwriting the best one.
- Compared 512 vs 8K tokenizers on test-split samples: 1.4556 → 3.1225
  characters/token, 6.52 → 2.69 tokens/identifier, zero unknown tokens; trained
  the 8K artifact on train-split text only and added a vocabulary-compatible
  6,901,760-parameter model config.
- Pretrained the 8K model from fresh weights on corpus v2: run
  `phase7-cycle2-8k-ba170e7334af`, 4,905/4,905 steps, 11,342,679 tokens, 367.3 s,
  validation loss 4.2655.
- Built `nyxo-code-instruct-v2-8k` with license/boilerplate filtering and
  kind-balanced sampling: 11,936 examples (9,634 train / 2,302 validation;
  completion 6,720 / debugging 4,652 / explanation 564), 20 train sources and 2
  source-disjoint validation sources.
- Ran Cycle 2 instruction fine-tune `phase7-cycle2-instruct-5b7ff4bc45c0` with
  prompt-masked loss and 4,000 replay sequences: 1,708/1,708 steps, 5,159,564
  tokens, 116.8 s, response-only validation loss 3.5345 → 2.2779.
- Evaluated pretrain, step 1281 and step 1708 on the 54-task held-out
  instruction suite and 25-task regression suite: instruction contract 70.4% at
  step 1708; regression non-empty 40% and contract 36%; response-token accuracy
  57.3%.
- Measured four fixed decoding presets: no-BOS/no-penalty is best for raw
  continuation (regression non-empty 64%), BOS + penalty 1.1 is best for
  instruction answers (70.4%); both results are documented without per-prompt
  tuning.
- Retained every Cycle 2 checkpoint and verified both the 512 baseline and the
  Cycle 2 pretrain checkpoint were unchanged after fine-tuning.
- Completed a five-checkpoint first-token audit (`scripts/diagnose_first_token.py`,
  `docs/evaluation/phase7_first_token_diagnostic.json`): immediate-EOS rate on
  raw code prompts is 8.0% for the 512 baseline, 0.0% after Cycle 1 SFT, 20.0%
  for 8K pretrain, 20.0% after two more pretraining epochs, and 24.0% after
  Cycle 2 SFT; the 15/25 empty regression outputs are 6 immediate EOS plus 9
  newline-then-EOS.
- Verified prompt masking token-alignment on 9,634/9,634 v2 and 6,964/6,964 v1
  examples with zero boundary mismatches, and confirmed train/inference
  instruction templates match.
- Measured corpus fragment boundaries: 32.8% end mid-line; EOS density is
  0.60% of tokens for the 512 tokenizer versus 1.38% for 8K.
- Measured SFT response shape: 98.6% single-line, mean 13.5 tokens, 64.6% of
  Python completion responses lost indentation, explanation share 4.4%, replay
  68.1% of supervised tokens.
- Ran the already-launched Cycle 3 continued-pretrain diagnostic
  `phase7-cycle3-8k-f169f5781ea5` to completion (9,810 steps, 22.69M tokens,
  575.8 s, validation 4.0344 → 3.9002, baseline SHA unchanged). It is retained
  as evidence only; no SFT was started from it and nothing was promoted.
- Wrote `docs/PHASE_7_STRATEGY_AUDIT.md` with the root-cause chain, the three
  priority improvements, and the exact proposed Cycle 4 (corpus v3) config.
- Preserved every historical dataset, checkpoint and tokenizer artifact.

## Explicitly not started

- No production-scale Transformer implementation.
- No foundation-model pretraining implementation.
- No vision encoder or multimodal training.
- No production inference or generation service.
- No coding-agent implementation.
- No public web service, desktop application, or unauthenticated API
  deployment. The only application is the owner-commissioned, loopback-only
  Repository Training Studio used as a local control surface.
- No production-scale model training or pretraining.
- No pretrained model weights downloaded.
- No checkpoint promotion. Two owner-authorized fine-tunes (Cycle 1 and Cycle 2)
  and one fresh 8K pretraining run have been executed; the frozen 512 baseline
  remains the reference model.
- No held-out evaluation result was used to promote or alter a checkpoint.
- No production tokenizer selection: the 8K artifact is used for Cycle 2
  experiments, while the 512 artifact and its checkpoint remain frozen and
  loadable. No 16K/24K/32K artifact was built.
- No 10M or larger training and no meaningful representative-data pretraining.
- No Phase 6 benchmark harness or public benchmark adapter implementation.
- No representative benchmark run and no performance claim.
- No code-execution sandbox and no unit-test pass-rate claim.
- No CUDA Toolkit, CMake, or Ninja installed.
- No commit, remote publication, deployment, purchase, or rental.

## Current blockers and constraints

- `nvidia-smi` still fails even though direct NVML and CUDA Driver API queries
  succeed; the exact executable-level cause remains unresolved.
- PyTorch CUDA execution is verified for the Phase 3 reference workload;
  Phase 4 smoke tests intentionally use small CPU configurations.
- The final production vocabulary size is still unselected. The representative
  corpus now supports a measured decision; the active 512 artifact remains in
  place and 8K/16K are documented candidates for separate approval.
- The 5M model is fully trained on corpus v2 for one epoch but remains far below
  usable coding capability; held-out evaluation is complete and negative.
- Corpus v2 is frozen and the first approved run completed; further runs and
  checkpoint promotion require new owner approval.
- Held-out test loss (2.685737) is lower than validation loss (2.981569) in
  every category; source isolation and exact-overlap checks are clean, but the
  18-source-per-split composition is a plausible cause and cannot be separated
  from other effects.
- No TypeScript compiler is installed, so TypeScript syntax validity is
  unmeasured; a delimiter-balance heuristic is not a syntax verdict.
- No exhaustive near-duplicate scan was run over all 156,960 training records
  per task; exact hashes and source isolation are clean.
- The corpus lost 91.0% of extracted candidates to the 256-token context limit
  under the 512 tokenizer; the run sees 32.3M tokens, not 259M. The corpus was
  never re-filtered after the 8K tokenizer was adopted, so the 8K model trained
  on the 8.4% subset selected by the old tokenizer. All 60 pinned local clones
  are intact, so corpus v3 can be rebuilt offline.
- Instruction data now totals 11,936 provenance-tracked v2 examples, but
  explanation coverage (564, 4.4% of training data) is far below the 27% target
  and limits explanation behaviour (16.7% contract at step 1708); no synthetic
  prose was fabricated.
- No execution sandbox exists, so unit-test pass rate is unmeasured and
  generated code is never executed.
- Cycle 2 response-token accuracy is 57.3%, still too low for full answers to
  match; exact match remained 0/54 on held-out instruction tasks.
- The 8K tokenizer fixed identifier fragmentation (2.69 tokens/identifier,
  3.12 chars/token) and reduced median sequence length, but the matching model
  received only one pretraining epoch (11.3M tokens) at peak LR 3e-3 with a
  single end-of-run validation point. Two extra diagnostic epochs improved
  validation loss 4.2655 → 3.9002 but did not change behaviour.
- Root cause of premature EOS (audited): every fixed-size corpus fragment is
  encoded with `add_special_tokens=True`, so EOS is appended at arbitrary
  boundaries; 32.8% of fragments end mid-line and EOS density is 2.3× higher
  under 8K than 512. The 8K pretrain checkpoint returns empty output on 72% of
  the regression prompts under the BOS+penalty preset; two extra pretraining
  epochs leave immediate EOS unchanged at 20.0%.
- Root cause of the "one line then stop" behaviour (audited): 98.6% of SFT
  responses are a single line, 64.6% of Python completion responses lost their
  indentation, and every response is stored as `strip()` + newline + EOS. The
  model never sees a multi-line answer.
- Fine-tuning no longer copies the template on unrelated probes under masked
  loss, but instruction contract (70.4%) is still below the 80% gate.
- The generation repetition penalty is applied to the last 64 prompt tokens as
  well as generated tokens (`src/model/generation.py:56-62`); it flips the
  argmax on 4–13% of audited tasks and is wrong for code continuation.
- The 256-token context still limits how much code and instruction fit together;
  the 8K tokenizer reduces but does not remove this pressure.
- Candidate larger-model memory and compute figures remain analytical estimates
  until measured pilots are approved.
- Historical 495K comparison is not exact: the available artifact is step 36
  while the historical table records step 2.
- Storage throughput remains unmeasured; free disk at preflight was 26.14 GiB.
- The Phase 3 reference model is approximately 495K parameters and is not a
  coding benchmark system.
- Phase 5B quality detectors are heuristic; only Python and JavaScript syntax
  are parsed, and no generated code is executed.

The observed shell view reports 14 logical processors and approximately 24.0
GiB of memory; these are environment observations, not a complete cloud-host
specification.

## Pending decisions

- Whether to approve the Cycle 4 plan in `docs/PHASE_7_STRATEGY_AUDIT.md`:
  rebuild corpus v3 from the 60 pinned local clones at function granularity
  with EOS only at true ends, pretrain from scratch, then SFT on multi-line
  indentation-preserving responses with ≥50% replay and a lower LR.
- Whether a code-execution sandbox is in scope so unit-test pass rate can be
  measured.
- Whether any experimental checkpoint should ever replace the research baseline
  (none is promoted today).
- Future hardware budget or external compute, if needed.
- Future licensing and release decisions.
- Whether demo/test repositories and the demo datasets in `studio/workspace`
  should be retained or purged.

## Next steps after owner decision

1. Read `docs/PHASE_7_STRATEGY_AUDIT.md` (root cause, evidence, three priority
   improvements, exact Cycle 4 configuration).
2. If approved, build corpus v3 and stage 1 pretraining as specified. Do not
   resume Cycle 3 SFT from the diagnostic checkpoints.
3. Do not promote a checkpoint or claim coding capability without a measured
   held-out improvement on both the instruction and regression suites, plus the
   continuation/EOS gates in the audit.

## Current acceptance assessment

| Acceptance criterion | Result |
| --- | --- |
| Root project exists | PASS |
| Requested directory scaffold exists | PASS |
| Required documentation exists | PASS |
| Vision, understanding, reasoning, coding, and visual intelligence documented | PASS |
| Benchmark-driven development established | PASS |
| Hardware constraints documented honestly | PASS |
| Dataset licensing/provenance requirements documented | PASS |
| No production-scale foundation-model training or implementation started | PASS |
| Phase 2 tokenizer implementation and tests completed | PASS |
| Phase 3 model reference implementation and tests completed | PASS |
| Phase 4 synthetic data/training pipeline and recovery tests completed | PASS |
| Phase 5 readiness and feasibility assessment completed | PASS |
| Phase 5A 5M technical pilot completed | PASS |
| Phase 5B coding data foundation completed | PASS |
| Coding schema/provenance/quality interfaces tested | PASS |
| 5M synthetic baseline recorded | PASS — 0/8 automated passes |
| Studio platform implemented and locally hosted on loopback | PASS |
| Studio acceptance suite | PASS — 28 tests |
| Existing NYXO suite after Studio integration | PASS — 73 tests |
| Studio frontend type check and production build | PASS |
| 85 candidates license-screened with evidence | PASS |
| 60 selected repositories acquired and verified | PASS — 60/60 completed |
| Corpus v2 built with whole-source split isolation | PASS — 196,200 records / 32.3M tokens |
| Independent read-only preflight validation | PASS — 0 optimizer steps |
| Tokenizer comparison 8K/16K/24K/32K vs 512 | PASS — no replacement |
| Training preflight prepared | PASS — approved and executed |
| Dataset frozen | PASS — corpus v2 |
| Production training started | PASS — run `3e00f898…` completed |
| Final validation loss | 2.98196 (perplexity 19.726) |
| Held-out test evaluation completed | PASS — 25 tasks, 0/25 exact, 0/25 passes |
| Held-out test loss | 2.685737 (perplexity 14.669) |
| Generated code executed | NO — no sandbox; parsing only |
| Checkpoint preservation during evaluation | PASS — SHA-256 unchanged |
| Phase 7 failure audit | PASS — 10 root causes with measurements |
| Instruction dataset v1 | PASS — 8,000 examples, train split only, provenance recorded |
| Cycle 1 fine-tune | PASS — 1,124/1,124 steps, val loss 2.660161 → 1.151826 |
| Held-out instruction suite (54 tasks) | COMPLETE — 0/54 exact, 68.5–74.1% contract |
| Instruction adherence gate (≥80%) | NOT MET |
| Syntax gate (≥90% valid) | NOT MET — 0/5 checkable |
| Functional gate (≥70% tests) | UNAVAILABLE — no sandbox |
| Response-token accuracy | 32.4% → 54.4% (measurable improvement) |
| Regression on 25-task suite | NO SEVERE REGRESSION — 0/25 exact before and after |
| Baseline checkpoint preserved | PASS — SHA-256 `767ee4b6…c89a` unchanged |
| Best checkpoint overwritten | NO — all Cycle 1 best checkpoints retained |
| Checkpoint promotion | NOT PERFORMED |
| 8K tokenizer artifact (train-split text only) | PASS — 3.1225 chars/token, 2.69 tokens/identifier, 0 unknown tokens |
| Instruction dataset v2 (8K) | PASS — 11,936 examples, boilerplate filtered, kind-balanced as supply allows |
| Cycle 2 pretrain (fresh 6.9M weights) | PASS — 4,905 steps, 11.34M tokens, val loss 4.2655 |
| Cycle 2 prompt-masked fine-tune | PASS — 1,708 steps, response val loss 2.2779 |
| Held-out instruction suite (Cycle 2) | 70.4% contract, 61.1% substantive, 0/54 exact |
| Identical-task comparison vs Cycle 1 | IMPROVED — contract 64.5% → 74.2%, substantive 38.7% → 54.8% |
| Regression on identical 25 tasks | SEVERE REGRESSION — non-empty 100% → 40%, contract 88% → 36% |
| Decoding presets measured | PASS — continuation 64% non-empty (no BOS), instruction 70.4% (BOS + 1.1) |
| Cycle 2 checkpoint promotion | NOT PERFORMED |
| Root-cause audit of EOS/empty-output regression | PASS — 5-checkpoint first-token probe, dataset and tokenizer measurements |
| Prompt-mask and template correctness | PASS — 0/9,634 v2 and 0/6,964 v1 boundary mismatches |
| Cycle 3 continued-pretrain diagnostic | COMPLETE — 9,810 steps, val 4.2655 → 3.9002, behaviour unchanged (20.0% immediate EOS) |
| Cycle 4 (corpus v3) plan | PROPOSED — awaiting owner approval |
| Frozen 512 baseline and 8K pretrain checkpoint preserved | PASS — both SHA-256 verified unchanged |
| Studio licence review, approval gates, and provenance verified | PASS |
| Studio live import → dataset → smoke training → evaluation walkthrough | PASS — smoke evidence only, not capability |
| Production training started during this work | YES — owner-authorized Phase 7 runs (Cycle 1, 8K pretrain, Cycle 2) |
| Production tokenizer vocabulary approved | PENDING OWNER REVIEW |
| Representative data and training stage approved | PENDING OWNER REVIEW |
| Studio scope and demo workspace accepted by owner | PENDING OWNER REVIEW |
| Documentation internally consistent | PASS, with historical Phase 1 audit clearly dated |
