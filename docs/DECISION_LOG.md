# NYXO-CODE Decision Log

This log records decisions, proposals, alternatives, and unresolved owner
choices. A proposal is not an approved implementation decision unless the log
contains an explicit approval reference.

## Status vocabulary

- **Adopted:** accepted for the stated scope.
- **Proposed:** recommended for review; not yet authorized for implementation.
- **Pending owner approval:** requires an explicit owner decision.
- **Deferred:** intentionally postponed until a dependency produces evidence.
- **Rejected:** not selected, with a recorded reason.

## Decisions and proposals

### D-0001 — Establish a separate NYXO-CODE project root

- **Date:** 2026-11-02
- **Status:** Adopted for Phase 0
- **Decision:** Use `C:\Users\Antplay\NYXO-CODE` as the project root.
- **Reason:** Keeps the research project separate from unrelated workspace
  content and supports the requested expandable structure.

### D-0002 — Phase 0 is documentation and scaffolding only

- **Date:** 2026-11-02
- **Status:** Adopted for Phase 0
- **Decision:** Create directories and specifications without implementing or
  training model components.
- **Reason:** The owner explicitly requires incremental, approval-gated work and
  prohibits model, tokenizer, vision, inference, agent, and web implementation
  during initialization.

### D-0003 — NYXO-CODE must be independently trained

- **Date:** 2026-11-02
- **Status:** Adopted as a project requirement
- **Decision:** The foundation model is to be implemented and trained from
  random initialization; pretrained model weights are not its foundation.
- **Reason:** Preserves the project's independence requirement and makes the
  training and architecture evidence part of the research contribution.
- **Implication:** Compute, data, and schedule feasibility must be measured
  honestly; a pretrained model cannot be used as a shortcut.

### D-0004 — Use benchmark-driven development

- **Date:** 2026-11-02
- **Status:** Adopted as a project requirement
- **Decision:** Capability and efficiency evaluations are gates throughout the
  roadmap, with public and custom evaluations documented before claims.
- **Reason:** Completion of training or fluent text is not evidence of coding
  intelligence.

### D-0005 — Dense decoder-only model as the first architecture candidate

- **Date:** 2026-11-02
- **Status:** Proposed; pending owner approval
- **Decision:** Start architecture experiments with a dense decoder-only causal
  Transformer rather than an MoE model.
- **Reason:** Lower implementation and debugging complexity, clearer memory
  accounting, and better suitability for tiny reference experiments.
- **Alternative considered:** MoE from the beginning. Deferred because routing,
  load balancing, memory, and communication would add complexity before a
  baseline exists.

### D-0006 — Provisional Transformer component candidates

- **Date:** 2026-11-02
- **Status:** Proposed; pending measurement and owner approval
- **Decision:** Investigate RoPE, causal self-attention, RMSNorm, gated
  feed-forward blocks, residual connections, and grouped-query attention as
  candidate defaults or efficiency variants.
- **Reason:** They are practical research candidates for a coding model, but no
  choice is final until numerical tests and small-scale comparisons exist.
- **Alternative considered:** Commit to a literature-derived configuration
  without ablation. Rejected because the project must document evidence.

### D-0007 — Progressive scale rather than immediate 2B–3B training

- **Date:** 2026-11-02
- **Status:** Adopted as the roadmap strategy
- **Decision:** Build tiny and small validation models before intermediate and
  potentially larger models.
- **Reason:** The 2B–3B ambition is secondary to understanding, coding quality,
  reasoning, visual capability, and efficiency; current compute is unverified.

### D-0008 — Modular multimodal pathway as the first visual candidate

- **Date:** 2026-11-02
- **Status:** Proposed; pending owner approval
- **Decision:** Investigate a modular vision encoder plus learned projection or
  resampling into the language model before considering a unified architecture.
- **Reason:** Enables isolated visual experiments, component replacement, and
  clearer failure analysis.
- **Alternatives considered:** Fully unified multimodal architecture and
  cross-attention-first design. Deferred for comparative experiments.

### D-0009 — Separate foundation model and coding agent

- **Date:** 2026-11-02
- **Status:** Adopted as an architectural boundary; implementation deferred
- **Decision:** Treat the autonomous software-engineering layer as a separate
  permissioned system around the model.
- **Reason:** Model generation and filesystem/command authority have different
  security, audit, and evaluation requirements.

### D-0010 — No data or weights in Phase 0

- **Date:** 2026-11-02
- **Status:** Adopted for Phase 0
- **Decision:** Do not download pretrained weights or large datasets, and do not
  approve training data during initialization.
- **Reason:** The owner explicitly prohibits those actions and requires a
  provenance/licensing policy first.

### D-0011 — Licensing remains undecided

- **Date:** 2026-11-02
- **Status:** Adopted as current status; future owner decision required
- **Decision:** Keep project licensing undecided. The root `LICENSE` file is a
  status notice and not a legal license.
- **Reason:** No ownership, distribution, or commercial terms were authorized.

### D-0012 — Treat hardware facts conservatively

- **Date:** 2026-11-02
- **Status:** Adopted
- **Decision:** Mark GPU identity, VRAM, driver, CUDA, and storage as UNKNOWN
  until directly verified.
- **Reason:** `nvidia-smi` could not initialize NVML in the current environment;
  an owner-reported RTX 5070 is not enough to finalize training choices.

### D-0013 — Generic dependency file is a proposal only

- **Date:** 2026-11-02
- **Status:** Adopted for Phase 0
- **Decision:** Record likely Python dependencies without installing them;
  leave PyTorch version selection to the verified hardware/software matrix.
- **Reason:** CUDA wheels and Python 3.14 compatibility must be checked before
  installation, and Phase 0 prohibits large dependency setup.

## Pending owner decisions

1. Approve or revise the Phase 0 specification.
2. Approve the dense decoder-only first-model candidate.
3. Approve the modular visual pathway for later investigation.
4. Approve the progressive scale strategy and current non-commitment to
   2B–3B feasibility.
5. Approve the Phase 1 environment-verification task.
6. Decide future licensing and release posture when ownership/legal review is
   available.

## Change protocol

Any change to a decision must add a new dated entry, preserve the previous
entry, identify the evidence, and state which roadmap or document sections are
affected.

## Phase 2 decisions

### D-0014 — Use an isolated Python 3.12 environment for tokenizer work

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 2
- **Decision:** Use `.venv/` created with Python 3.12.10. Do not modify the
  global Python 3.14 installation.
- **Reason:** The Phase 1 audit found Python 3.12 available with a clean package
  state and identified the active Python 3.14 user site as a reproducibility
  risk.

### D-0015 — Pin minimal Phase 2 dependencies

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 2
- **Decision:** Install `tokenizers==0.23.3` and `pytest==9.1.1` into `.venv/`.
  Record the complete transitive environment in `requirements-phase2.lock.txt`.
- **Reason:** Tokenizer training/evaluation can remain CPU-only; PyTorch, CUDA
  Toolkit, CMake, Ninja, and other large dependencies are unnecessary here.
- **License note:** Hugging Face Tokenizers is used as an external Apache-2.0
  library. The project does not vendor or relicense it.

### D-0016 — Select Byte-Level BPE as the Phase 2 tokenizer baseline

- **Date:** 2026-11-03
- **Status:** Adopted for the Phase 2 baseline; owner handoff review pending
- **Decision:** Use Byte-Level BPE with identity normalization,
  `add_prefix_space=False`, and a complete byte alphabet.
- **Evidence:** On the 28-record fixture, the candidate achieved exact
  round-trip reconstruction. On five unseen-input probes it reconstructed 5/5
  with zero unknown tokens. The tested Unigram candidate was more compact but
  reconstructed 0/5 unseen probes and emitted eight unknown tokens.
- **Alternative considered:** Unigram with Metaspace. Deferred for possible
  future representative-corpus comparison.

### D-0017 — Reserve a small stable special-token namespace

- **Date:** 2026-11-03
- **Status:** Adopted for tokenizer version 0.1.0
- **Decision:** Reserve 11 tokens with IDs 0–10 for padding, unknown, sequence
  boundaries, future roles/tools, code regions, and a future image marker.
- **Reason:** Provides a stable model-facing namespace without implementing the
  future conversation or multimodal protocol.

### D-0018 — Keep the production vocabulary size undecided

- **Date:** 2026-11-03
- **Status:** Pending owner approval and representative data
- **Decision:** Use a 512-token artifact only for fixture validation. Do not
  treat it as the production vocabulary.
- **Evidence:** Requested 8K, 16K, 24K, and 32K experiments saturated at the
  fixture's available vocabulary and could not distinguish real-world choices.

### D-0019 — Initialize local Git without publication

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 2
- **Decision:** Initialize the local repository so source/configuration identity
  can be tracked later. Do not commit, create a remote, or push.
- **Reason:** Reproducibility requires revision identity, while publication and
  release remain owner-controlled decisions.

### D-0020 — Preserve Phase 1 as a historical audit

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Keep `docs/PHASE_1_HARDWARE_AUDIT.md` as a dated snapshot whose
  “Phase 2 not started” wording reflects its audit point. Update live status,
  roadmap, and architecture metadata separately.
- **Reason:** Avoid rewriting historical evidence while resolving status drift.

### D-0021 — Update live project-status metadata after Phase 2

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Update the live status fields in `README.md`,
  `MASTER_SPECIFICATION.md`, `SYSTEM_ARCHITECTURE.md`,
  `DEVELOPMENT_ROADMAP.md`, `PROJECT_STATUS.md`, and `AI_AGENT_RULES.md` to
  reflect the completed Phase 2 tokenizer work. Keep the dated Phase 1 audit
  unchanged.
- **Reason:** The Phase 0/Phase 1 status text was historical and conflicted
  with the owner-authorized Phase 2 state. The technical requirements remain
  unchanged; only live status and tokenizer implementation references are
  updated.

### D-0022 — Use PyTorch CUDA 12.8 for the Phase 3 reference backend

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 3
- **Decision:** Install `torch==2.11.0+cu128` and `numpy==2.5.4` only inside
  the existing `.venv`. Select `cuda:0` when available and retain CPU fallback.
- **Evidence:** PyTorch reported CUDA available, detected one RTX 5070 with
  capability `(12, 0)`, and completed a CUDA matrix operation.
- **Constraint:** This verifies the reference backend only; it does not imply
  production-scale training feasibility.

### D-0023 — Adopt the Phase 3 reference Transformer configuration

- **Date:** 2026-11-03
- **Status:** Adopted for the reference implementation; not a final model decision
- **Decision:** Use a two-layer decoder-only Transformer with four attention
  heads, 128-dimensional embeddings, 512-dimensional feed-forward layers,
  learned positional embeddings, pre-norm LayerNorm, GELU, explicit causal
  masking, tied embeddings, and a 256-token context.
- **Reason:** The configuration is small enough for inspectable CPU/GPU tests and
  exercises the complete tokenizer-to-checkpoint path.
- **Alternatives deferred:** RoPE, RMSNorm, fused attention, KV caching, MoE,
  distributed training, and production context scaling.

### D-0024 — Resolve model vocabulary from the loaded tokenizer

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Model construction requires a resolved vocabulary obtained from
  `NyxoTokenizer.vocab_size`; the model does not hardcode a production size.
- **Reason:** The Phase 2 512-token artifact is validation-only and production
  vocabulary selection remains undecided.

### D-0025 — Keep Phase 4 blocked after the reference run

- **Date:** 2026-11-03
- **Status:** Adopted for the pre-authorization Phase 3 handoff; superseded by
  D-0030 after Phase 4 authorization
- **Decision:** The tiny synthetic training/generation run validates the
  implementation path but does not authorize data acquisition, scaling, or the
  Phase 4 pipeline.
- **Reason:** The run reduced training loss but cannot establish coding ability
  or generalization.

### D-0026 — Defer KV-cache optimization beyond the Phase 3 reference scope

- **Date:** 2026-11-03
- **Status:** Adopted for the current handoff
- **Decision:** Keep the Phase 3 generation path simple and uncached. Defer KV
  caching and its equivalence tests to a later performance-focused phase.
- **Reason:** The authorized Phase 3 objective is a correct, inspectable model
  and tokenizer integration baseline; caching is an optimization rather than a
  prerequisite for the reference forward/generation path.

### D-0027 — Restrict Phase 4 data execution to original synthetic fixtures

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 4
- **Decision:** Implement and test the data pipeline only against small,
  original, project-authored synthetic JSONL. Do not download, scrape, or add
  external, private, or unclear-license data.
- **Reason:** The owner authorized infrastructure validation but explicitly
  prohibited nontrivial external dataset acquisition. This provides evidence
  for provenance and recovery behavior without creating a production corpus.

### D-0028 — Use immutable provenance and split identities

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 4
- **Decision:** Every source carries a content hash, license/privacy review,
  preprocessing version, and owner approval reference. Split assignments carry
  their own deterministic identity and cannot be silently replaced.
- **Reason:** Stable data identity is required for leakage prevention,
  reproducible training, and checkpoint recovery.

### D-0029 — Keep Phase 4 checkpoints separate from the Phase 3 reference

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 4
- **Decision:** Phase 4 checkpoints use unique atomic files under run directories,
  SHA-256 sidecars, retention controls, optimizer/scheduler/RNG state, and
  manifest metadata. `checkpoints/phase3_reference_model.pt` is never written.
- **Reason:** Recovery state is broader than the Phase 3 model-only checkpoint,
  and the Phase 3 artifact must remain a stable reference.

### D-0030 — Make Phase 5 an explicit post-Phase-4 approval gate

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Do not acquire representative data or begin scaling experiments
  after Phase 4. Require owner approval of data rights, corpus strategy,
  compute/storage budget, and Phase 4 limitations first.
- **Reason:** Synthetic pipeline tests establish infrastructure only; they do
  not establish model capability or production-data readiness.

### D-0031 — Treat Phase 5 as readiness assessment before scaling training

- **Date:** 2026-11-03
- **Status:** Adopted for the current Phase 5 handoff
- **Decision:** Complete baseline verification, analytical scaling estimates,
  tokenizer research, strategy documents, and a tiny feasibility probe before
  any meaningful scaling training. Do not train 100M+ candidates automatically.
- **Reason:** The current fixture cannot support coding-quality conclusions and
  the available single GPU requires measured memory/throughput evidence.

### D-0032 — Recommend a staged 5M then 10M pilot ladder

- **Date:** 2026-11-03
- **Status:** Recommended; owner approval required before execution
- **Decision:** If representative data and tokenizer policy are approved, use a
  5M technical recovery/throughput pilot first, then a 10M quality pilot only if
  data, evaluation, and systems gates pass.
- **Reason:** The analytical planning estimates fit these candidates with the
  largest margin while preserving a path toward coding-specialist evidence.

### D-0033 — Keep production tokenizer vocabulary undecided

- **Date:** 2026-11-03
- **Status:** Deferred pending representative corpus
- **Decision:** Do not replace the 512-token Phase 2 artifact or select 8K,
  16K, 24K, or 32K as production. The Phase 5 fixture comparison is research
  evidence only because all requested sizes saturated at 1,069 actual entries.
- **Reason:** Vocabulary quality depends on code, multilingual, identifier,
  whitespace, and long-context statistics unavailable in the fixture.

### D-0034 — Preserve the Phase 3 architecture as the scaling reference

- **Date:** 2026-11-03
- **Status:** Adopted for planning
- **Decision:** Keep the dense decoder-only model as the correctness reference.
  Evaluate RoPE, RMSNorm, SwiGLU, mixed precision, and efficient attention as
  isolated, matched-budget experiments rather than combining changes.
- **Reason:** Attribution, checkpoint compatibility, and failure analysis are
  more valuable than adopting multiple unmeasured changes at once.

### D-0035 — Adopt the Phase 5A approximately 5M pilot configuration

- **Date:** 2026-11-03
- **Status:** Adopted for the technical pilot; not a final production architecture
- **Decision:** Use six decoder layers, four attention heads, 256 hidden units,
  1,024-dimensional GELU feed-forward layers, learned positions, pre-norm
  LayerNorm, tied embeddings, 256-token context, and FP32.
- **Evidence:** The resolved model contains 4,935,680 trainable parameters and
  completed measured CUDA forward/backward execution.
- **Compatibility:** It has a distinct configuration/checkpoint identity and
  does not modify the Phase 3 reference checkpoint.

### D-0036 — Keep Phase 5A tokenizer validation-only

- **Date:** 2026-11-03
- **Status:** Adopted for the technical pilot
- **Decision:** Use the existing 512-token Phase 2 artifact for Phase 5A. Do
  not select or replace a production vocabulary from the synthetic fixture.
- **Reason:** The approved fixture cannot distinguish 8K/16K/24K/32K tokenizer
  choices; production vocabulary selection requires a representative approved
  corpus.

### D-0037 — Stop after the Phase 5A technical pilot

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Do not start 10M+ training, long-running pretraining, or acquire
  representative coding data after Phase 5A without explicit owner approval.
- **Evidence:** The 5M model completed a six-update CUDA smoke run and exact
  recovery comparison, but the 16-sample synthetic fixture cannot establish
  coding capability.

### D-0038 — Add a versioned coding-task data contract

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 5B foundation work
- **Decision:** Use `CodingTaskRecord` with required source/license/hash/
  preprocessing/quality/split provenance and optional task-specific content.
- **Reason:** Coding, understanding, multilingual, repository, and evaluation
  examples need one auditable boundary without forcing irrelevant fields onto
  every record.

### D-0039 — Keep evaluation records outside training

- **Date:** 2026-11-03
- **Status:** Adopted
- **Decision:** Evaluation tasks require `evaluation_only=true`, a protected
  non-training split, a separate manifest, and exact/near leakage checks.
- **Evidence:** Phase 5B validation and baseline runner enforce the contract;
  the original eight-task fixture is marked `approved_for_training=false`.

### D-0040 — Record the current 5M baseline without capability claims

- **Date:** 2026-11-03
- **Status:** Adopted for Phase 5B
- **Decision:** Evaluate the preserved Phase 5A checkpoint with prompts,
  continuation-only scoring, decoding metadata, checkpoint hash, outputs, and
  failure categories.
- **Evidence:** Eight original synthetic tasks produced 0/8 automated passes:
  four empty continuations and four expected-content failures.

### D-0041 — Keep production tokenizer and data mixture undecided

- **Date:** 2026-11-03
- **Status:** Deferred pending owner approval and representative corpus
- **Decision:** Do not replace the 512-token validation artifact or finalize
  language/task percentages in Phase 5B.
- **Reason:** The available fixture cannot measure code fertility, multilingual
  efficiency, source balance, or representative quality.

### D-0042 — Acquire a 60-repository licence-approved corpus

- **Date:** 2026-11-05
- **Status:** Adopted for the corpus build
- **Decision:** Acquire 54 newly selected repositories plus 6 reused sources
  (60 total) from the 85 screened candidates. Exclude Git (GPL-2.0),
  TheAlgorithms/JavaScript (GPL-3.0), and `build-your-own-x` (no licence file);
  keep CPython and mypy pending.
- **Evidence:** `docs/REPOSITORY_LICENSE_REGISTER.md`,
  `docs/REPOSITORY_ACQUISITION_REPORT.md`; 60/60 selected repositories reached
  `completed`, with pinned-commit and sample-count verification.
- **Reason:** Permissive licences only, whole-repository provenance, and enough
  language/task diversity for a first representative corpus.

### D-0043 — Manually approve ripgrep after licence-detector failure

- **Date:** 2026-11-05
- **Status:** Adopted, owner-review equivalent recorded as manual
- **Decision:** Approve BurntSushi/ripgrep at commit `91f5d22ef48b` after
  inspecting the clone: `COPYING` is the Unlicense, `LICENSE-MIT` contains the
  full MIT text, and the README states the dual Unlicense/MIT offer.
- **Evidence:** `COPYING` SHA-256
  `01c266bced4a434da0051174d6bee16a4c82cf634e2679b6155d40d75012390f`;
  Studio record `license_auto=false`.
- **Reason:** The automated detector failed on `COPYING`; the no-auto-approval
  rule requires documented manual evidence instead of assuming permission.

### D-0044 — Build corpus v2 with whole-repository splits

- **Date:** 2026-11-05
- **Status:** Adopted as the current representative corpus; not frozen
- **Decision:** Build `nyxo-code-coding-corpus-v2` from the 60 approved
  repositories with exact/near deduplication, evaluation-fixture exclusion,
  256-token context filtering, 80/10/10 splits, seed 1337, and required
  whole-source isolation.
- **Evidence:** 196,200 records / 32,327,742 tokens;
  156,960 / 19,620 / 19,620; split mode `source`; 60 sources each in exactly one
  split; `source_leakage_applied=true`.
- **Reason:** The historical v2 dataset used `dedup_group` mode and leaked six
  sources across splits. The new build satisfies the repository-isolation
  requirement rather than approximating it.

### D-0045 — Keep the active tokenizer; 8K/16K is future work

- **Date:** 2026-11-05
- **Status:** Adopted; tokenizer replacement remains deferred
- **Decision:** Do not replace the 512-vocab production artifact and do not
  install any candidate as the project tokenizer. Record 8,192 and 16,384 as the
  strongest future candidates; keep their research artifacts isolated under
  `studio/workspace/tokenizer_research/candidates/`.
- **Evidence:** `docs/PRODUCTION_TOKENIZER_COMPARISON.md`: 8,192 vocab gives
  2.263× compression and keeps 98.6% of samples within 256 tokens, but raises
  the same architecture to 6,901,760 parameters.
- **Reason:** The standing constraint forbids tokenizer replacement without
  explicit owner approval; the 8K result is evidence for a separate experiment,
  not authorization to change the artifact.

### D-0046 — Propose one FP32 linear-schedule epoch for the first corpus run

- **Date:** 2026-11-05
- **Status:** Proposed only; requires owner approval
- **Decision:** Propose `phase6-corpus-v2-5m-1ep`: unchanged 4,935,680-parameter
  model and 512 tokenizer, one epoch, batch 16, gradient accumulation 2, LR 3e-4,
  warmup 200, linear decay, FP32, checkpoints every 250 updates.
- **Evidence:** Measured batch-16 forward/backward 0.0468 s and 744 MB allocated;
  ~4,905 updates; estimated 10–20 minutes.
- **Reason:** The project supports FP32 and a linear scheduler only; bf16/cosine
  are not implemented. One epoch on 26.15M train tokens is a measured first
  step, not a capability claim.

### D-0047 — Require separate approval to freeze and to train

- **Date:** 2026-11-05
- **Status:** Adopted as a hard gate
- **Decision:** Stop at `docs/TRAINING_PREFLIGHT.md`. Freezing corpus v2 and
  starting the proposed run each require an explicit owner approval reference.
- **Evidence:** Studio's read-only preflight returns `ready=false` with the sole
  error that the dataset is `ready`, not `frozen`; config hash
  `e7ff3d1c1d35d08a8e6a91758a7a088a31c0e21c6f63b92ff5fc5b5ba64f441a`.
- **Reason:** Freezing is effectively immutable for training and the mission
  forbids automatic training starts; both are owner decisions.

### D-0048 — Cancel the duplicate corpus build and keep build v2

- **Date:** 2026-11-05
- **Status:** Adopted
- **Decision:** Cancel the accidental first submission (`e3c496b4…`) and retain
  the second completed build (`9510e2bb…`) for `nyxo-code-coding-corpus-v2`.
- **Evidence:** The first job was cancelled through `POST /api/jobs/{id}/cancel`;
  its dataset was marked failed with an explanatory supersession note. Build v2
  is `ready` with verified counts and hashes.
- **Reason:** Two concurrent builds of the same corpus would duplicate work and
  create ambiguous provenance; one verified dataset is authoritative.

### D-0049 — Execute the approved corpus-v2 training run

- **Date:** 2026-11-05
- **Status:** Executed and completed
- **Decision:** On explicit owner instruction, freeze `nyxo-code-coding-corpus-v2`
  and run `phase6-corpus-v2-5m-1ep` with the exact preflighted configuration and
  hash `e7ff3d1c…f441a`.
- **Evidence:** Run ID `3e00f898b6fe4b3e9aa46aace844bb68`, approval reference
  `owner-approval-2026-11-05-freeze-corpus-v2-phase6-training`; 4,905/4,905
  updates, 26,153,642 tokens, final train loss 2.7177, validation loss
  2.98196 (perplexity 19.726), 12m23s.
- **Preservation:** Three final checkpoints retained
  (`step_00004500/00004750/00004905`), all verified. Existing datasets,
  checkpoints and the active tokenizer were not modified.

### D-0050 — Evaluate the corpus-v2 checkpoint on the held-out test split; do not promote

- **Date:** 2026-11-05
- **Status:** Executed; promotion withheld
- **Decision:** Evaluate `checkpoint_step_00004905.pt` from run
  `3e00f898b6fe4b3e9aa46aace844bb68` on the independent, source-disjoint test
  split plus original synthetic probes, using the existing harness. Do not
  train, fine-tune, execute generated code, or promote the checkpoint.
- **Evidence:** `docs/CORPUS_V2_HELDOUT_EVALUATION.md`; 25 tasks (12 held-out
  code completions across Python/JavaScript/TypeScript and 13 synthetic probes);
  0/25 exact matches, 0/12 parseable substantive Python/JavaScript completions,
  0/25 harness passes; test loss 2.685737 (perplexity 14.669) versus validation
  2.981569. Historical `core_v1` and phase5b metrics reproduced exactly for the
  5M step-420 checkpoint.
- **Reason:** The owner requested a genuine capability evaluation, not another
  training run. Lower loss does not imply usable code, and no sandbox exists to
  measure functional correctness, so TypeScript syntax and unit-test pass rate
  remain unmeasured.
- **Preservation:** Checkpoint size 59,336,795 bytes and SHA-256
  `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a`
  unchanged; `.sha256` sidecar matches; no datasets, checkpoints or tokenizer
  artifacts were modified.

### D-0051 — Phase 7 Cycle 1: instruction fine-tune from the preserved baseline

- **Date:** 2026-11-06
- **Status:** Executed; evaluated; no promotion
- **Decision:** Fine-tune the corpus-v2 baseline checkpoint on
  `nyxo-code-instruct-v1` (8,000 provenance-tracked examples built only from the
  train split) with the unchanged 512-tokenizer and 4,935,680-parameter
  architecture, then evaluate on a new 54-task held-out instruction suite built
  from test-split sources plus the published 25-task regression suite.
- **Evidence:** Run `phase7-cycle1-instruct-d949013b0b39`, config hash
  `d949013b0b39…bf2f92`; 1,124/1,124 steps, 7,337,420 tokens, 90.4 s, peak VRAM
  1,380.2 MB; instruction validation loss 2.660161 → 1.151826; response-token
  accuracy 32.36% → 54.37%. Instruction-format compliance 18.5% → 68.5%
  (BOS + repetition penalty) and 74.1% under legacy decoding; degenerate
  instruction output 7.4% → 0%. Exact match remained 0/54 and 0/25; syntax
  0/5 checkable; no sandbox, so functional pass rate is unavailable.
- **Reason:** This is the first Cycle 1 step of the approved Phase 7 improvement
  loop, targeting the audited cause "no instruction/response data". Lower
  full-sequence loss alone would not justify any claim; the behavioural
  held-out metrics are the decision basis.
- **Selection:** Step 1124 is the experimental best candidate (highest response
  accuracy, lowest response loss, highest legacy-decoding compliance) but is
  **not promoted**. The difference from step 281 is one task out of 54 and is
  treated as noise.
- **Preservation:** Baseline SHA-256 `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a`
  verified unchanged. All nine Cycle 1 checkpoints retained; the tokenizer,
  corpus v2 and historical reports were not modified.
- **Report:** `docs/PHASE_7_CYCLE1_REPORT.md`


### D-0052 — Phase 7 Cycle 2: 8K vocabulary, fresh pretraining, prompt-masked tuning

- **Date:** 2026-11-06
- **Status:** Executed; evaluated; no promotion
- **Decision:** Adopt the measured 8K byte-level BPE artifact for Cycle 2
  experiments, pretrain a vocabulary-compatible 6,901,760-parameter model from
  fresh weights on the frozen corpus-v2 train split for one epoch, then
  fine-tune it on `nyxo-code-instruct-v2-8k` with prompt tokens masked out of
  the loss and 4,000 replay sequences. Evaluate on the same 54-task held-out
  instruction suite and 25-task regression suite.
- **Evidence:** Pretrain run `phase7-cycle2-8k-ba170e7334af` (config hash
  `ba170e73…471d86`): 4,905 steps, 11,342,679 tokens, 367.3 s, validation loss
  4.2655. Instruction run `phase7-cycle2-instruct-5b7ff4bc45c0` (config hash
  `5b7ff4bc…b2d0ae`): 1,708 steps, 5,159,564 tokens, 116.8 s, response-only
  validation loss 3.5345 → 2.2779, response-token accuracy 57.3%. On the 31
  instruction tasks identical across cycles: substantive 38.7% → 54.8%,
  contract 64.5% → 74.2%, delimiter balance 32.3% → 45.2%. On the identical
  25-task regression suite: non-empty 100% → 40%, contract 88% → 36%.
- **Reason:** The tokenizer comparison measured a 2.1× compression gain and the
  masked loss targets the audited template-copying failure. The mixed result is
  recorded honestly: instruction behaviour improved, but raw continuation
  regressed, so the cycle does not meet the promotion rule.
- **Selection:** `checkpoint_best_step_00001708.pt` is the Cycle 2 experimental
  best (lowest response validation loss 2.2779 and highest instruction contract
  70.4%) but is **not promoted**. No checkpoint was selected on training loss
  alone.
- **Preservation:** Frozen 512 baseline SHA-256
  `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a`
  unchanged; 8K pretrain checkpoint SHA-256
  `cd4b897ede1c80dbb836007d985e2a30054162461a4b4225aba0abf7768c66aa`
  verified unchanged after fine-tuning. All Cycle 1 and Cycle 2 checkpoints,
  datasets, tokenizers and reports retained.
- **Report:** `docs/PHASE_7_CYCLE2_REPORT.md`
