# NYXO-CODE Development Roadmap

**Roadmap status:** Proposed, approval-gated  
**Current phase:** Phase 5B — coding intelligence data foundation  
**Implementation status:** Phase 5B foundation complete; acquisition and training blocked pending owner review

## 1. Delivery model

NYXO-CODE will be built in small, evidence-producing stages. A phase is not
complete because files were written; it is complete when its deliverables,
automated checks, documentation, and acceptance criteria are satisfied.

Each phase produces:

- A narrow technical objective.
- Versioned implementation or research artifacts.
- Automated tests appropriate to the risk.
- A reproducible verification command or run record.
- Updated documentation and decision entries.
- An explicit owner approval gate before dependent work begins.

## 2. Phase map

```text
Phase 0 Foundation
        |
        v
Phase 1 Environment and measurement foundation
        |
        +--------------------+
        v                    v
Phase 2 Tokenizer        Phase 3 Model reference core
        \                    /
         v                  v
          Phase 4 Data and training pipeline
                         |
                         v
                 Phase 5 Text-only scaling
                         |
              +----------+-----------+
              v                      v
       Phase 6 Evaluation       Phase 7 Vision
              |                      |
              +----------+-----------+
                         v
                 Phase 8 Agent layer
                         |
                         v
                 Phase 9 Productization
```

Some evaluation work begins in Phase 1 and continues through every phase.
Vision data policy can be designed earlier, but visual model implementation is
dependent on the text and data foundations.

## 3. Phase 0 — foundation and specification

**Status:** Complete and approved.

### Deliverables

- Project identity and scope.
- Required documentation set.
- Expandable directory scaffold.
- Dependency proposal without installation.
- Git ignore rules for large/private/generated artifacts.
- Hardware observation and unknowns record.
- Approval questions and next-step definition.

### Acceptance criteria

- All required documents exist and are internally consistent.
- No model or fake functionality is implemented.
- No data, weights, or large dependencies are downloaded.
- Hardware claims distinguish observations from assumptions.
- Phase 1 transition was approval-gated and has been completed.

## 4. Phase 1 — environment and measurement foundation

**Depends on:** owner approval of Phase 0.  
**Objective:** establish a reproducible, observable development environment.

### Work

- Verify OS, Python, CPU, RAM, storage, GPU model, VRAM, driver, CUDA, and
  framework compatibility.
- Decide supported development environments and an environment lock strategy.
- Create minimal project configuration and structured logging conventions.
- Create test and evaluation record schemas.
- Build hardware inspection and environment-report scripts.
- Confirm that no restricted data or weights enter the repository.

### Acceptance criteria

- A machine-readable environment report is reproducible.
- GPU visibility and CUDA compatibility are verified or explicitly blocked.
- A minimal test command runs successfully.
- A first experiment record can be created without model training.

**Status:** Complete; audit recorded in `docs/PHASE_1_HARDWARE_AUDIT.md`.

## 5. Phase 2 — tokenizer research and implementation

**Depends on:** Phase 1 and approved tokenizer design.  
**Objective:** develop a reversible, code-aware, multilingual tokenizer.

**Status:** Implementation and synthetic-fixture evaluation complete; owner
handoff review pending. The final production vocabulary size remains undecided.

### Work

- Define corpus slices and tokenizer evaluation metrics.
- Compare candidate algorithms and vocabulary sizes on approved sample data.
- Measure code fertility, whitespace/indentation behavior, Unicode, Hindi,
  Hinglish, identifiers, URLs, markup, and malformed input.
- Implement training, serialization, encode/decode, and compatibility tests.
- Version vocabulary and tokenizer configuration.

### Acceptance criteria

- Round-trip and boundary behavior are tested.
- Metrics and sample sources are documented.
- The chosen tokenizer has owner approval and a versioned artifact.

## 6. Phase 3 — model reference core

**Depends on:** Phase 1; tokenizer interface may be mocked only in tests until
Phase 2 is complete.  
**Objective:** implement and numerically verify a tiny decoder-only reference
model from random initialization.

**Status:** Complete for the tiny reference scope; Phase 4 handoff review
pending.

### Work

- Implement configuration validation and parameter accounting.
- Implement embeddings, positional mechanism, attention, normalization,
  feed-forward blocks, residuals, language-modeling head, and causal masking.
- Add numerical and shape tests, gradient checks where useful, and overfit tests
  on a tiny controlled batch.
- Implement a minimal reference generation path; defer KV-cache optimization to
  a later performance-focused phase.

### Acceptance criteria

- Forward and backward passes pass automated tests.
- Causal masking prevents future-token leakage.
- Greedy and EOS-controlled generation pass automated tests.
- A tiny model completes a reproducible gradient-update smoke test.
- No pretrained weights are loaded.

## 7. Phase 4 — data and training pipeline

**Depends on:** Phases 1–3 and approved dataset policy.  
**Objective:** create a provenance-first, restartable training pipeline.

**Status:** Complete for the authorized original synthetic-fixture scope. Phase
5 remains blocked pending owner approval of representative data, compute, and
scaling decisions.

### Work

- Implement source manifests, license records, and preprocessing versions.
- Add quality filters, deduplication, contamination controls, and split logic.
- Add streaming/sharding, batching, accumulation, mixed precision where
  verified, checkpoint recovery, and telemetry.
- Run pipeline-only tests and tiny synthetic training smoke tests.

Implemented artifacts are documented in `docs/PHASE_4_COMPLETION_REPORT.md`.

### Acceptance criteria

- Every training sample can be traced to a manifest and transformation version.
- A run can stop and resume with documented state.
- Train/validation separation is tested.
- No unreviewed source enters an approved training manifest.

## 8. Phase 5 — text-only scaling experiments

**Depends on:** Phase 4 and approved compute budget.  
**Objective:** establish evidence for data mix, scale, and architecture choices.

**Status:** Readiness and feasibility assessment complete. The verified baseline,
analytical candidate ladder, tokenizer comparison, data/objective/evaluation
strategy, and budgets are documented. Actual scaling training requires explicit
approval of representative data, tokenizer policy, compute, storage, and pilot
scope.

### Work

- Train progressively larger randomly initialized models within approved
  resource limits.
- Compare dense architecture variants and, only if justified, sparse variants.
- Track loss, coding metrics, instruction metrics, throughput, memory, and cost.
- Run ablations for data mixtures, context length, tokenizer versions, and
  training schedules.

Phase 5 readiness artifacts are documented in
`docs/PHASE_5_READINESS_REPORT.md` and `docs/PHASE_5_EXPERIMENT_PLAN.md`.

### Acceptance criteria

- Results are reproducible from configs and manifests.
- Scaling decisions use measured quality/efficiency tradeoffs.
- The project records whether the 2B–3B ambition is feasible, deferred, or
  rejected under current compute.

### Phase 5B — coding intelligence data foundation

**Status:** Complete for schema, provenance, quality, evaluation interface, and
analytical storage planning. No external dataset was acquired and no full coding
training was started.

- Coding-task taxonomy and understanding-task specification documented.
- Versioned coding records enforce source/license/hash/split metadata.
- Coding quality checks preserve content and report rejection reasons.
- Evaluation-only records and exact/near leakage checks are implemented.
- The existing 4,935,680-parameter checkpoint has a reproducible synthetic
  baseline: 0/8 automated passes, with all failures recorded.
- Production vocabulary, data mixture, representative data, and the next
  training pilot remain owner decisions.

## 9. Phase 6 — benchmark and evaluation system

**Depends on:** Phase 1; meaningful model evaluation depends on Phase 5 and the
Phase 5B data/evaluation foundation.  
**Objective:** operate a contamination-aware, reproducible evaluation harness.

### Work

- Add public coding benchmark adapters and version records.
- Add custom multilingual, ambiguity, context, repository, and efficiency sets.
- Define scoring, pass criteria, tool permissions, and report formats.
- Build regression tracking and controlled comparison procedures.

### Acceptance criteria

- A benchmark run produces a complete reproducibility bundle.
- Test data is protected from training manifests.
- No score is reported without its conditions and uncertainty/variance context.

## 10. Phase 7 — multimodal visual intelligence

**Depends on:** approved visual data policy, Phase 5 text baseline, and compute
review.  
**Objective:** train and evaluate actual visual understanding for software work.

### Work

- Finalize image provenance and privacy controls.
- Build visual data preprocessing and alignment checks.
- Compare modular projector/cross-attention and other approved strategies.
- Train small visual experiments and visual-language alignment objectives.
- Evaluate screenshots, UI structures, errors, diagrams, comparisons, and
  screenshot-to-code tasks.

### Acceptance criteria

- Visual capability is demonstrated by task results, not upload support alone.
- Visual and text regressions are tracked together.
- Image sources, transformations, and rights are reproducible.

## 11. Phase 8 — coding agent

**Depends on:** approved agent security design, stable inference, and evaluation.

### Work

- Define workspace authorization and operation schemas.
- Add sandboxed command execution and file access.
- Add plan/act/test/inspect loops with logs and reversible edits.
- Add approval handling for destructive, network, credential, and Git actions.
- Evaluate repository-level tasks in isolated fixtures.

### Acceptance criteria

- Unauthorized operations are blocked.
- Every action is logged with scope and result.
- Failure recovery and rollback behavior are tested.
- Agent benchmark results are reproducible and separated from raw model scores.

## 12. Phase 9 — productization and distribution

**Depends on:** stable model/agent quality, ownership decisions, and release
approval.

### Work

- Evaluate desktop, web, local, cloud, and API surfaces.
- Add project workspaces, history, image inputs, and model management.
- Define operational monitoring, privacy controls, and support processes.
- Resolve licensing, trademark, weight-release, and commercial strategy.

### Acceptance criteria

- Product boundaries and permissions are documented.
- Release artifacts have approved ownership and licensing.
- Deployment performance and failure behavior are measured.

## 13. Approval gates

The owner must explicitly approve:

- Transition from Phase 0 to Phase 1.
- Any purchase or rental of compute.
- Any external model weights or nontrivial external implementation used in the
  training path.
- Any dataset acquisition or license acceptance.
- The first trainable architecture.
- Any public benchmark claim.
- Any publication, release, or transfer of source, data, or weights.
- Agent permissions that can modify files, execute commands, access networks,
  or alter Git history.

## 14. Exact next gate

The next task remains the owner-gated **Phase 5 text-only scaling pilot**. It
must not begin until representative data, licensing/provenance evidence,
compute budget, tokenizer policy, and the limits of the synthetic measurements
are approved.

### Phase 5A — first 5M technical pilot

**Status:** Complete for controlled synthetic-fixture validation. A 4,935,680-
parameter model completed CUDA numerical measurements, a six-update smoke run,
and exact checkpoint recovery. The Phase 3 reference checkpoint remains
unchanged. No 10M or larger training started.
