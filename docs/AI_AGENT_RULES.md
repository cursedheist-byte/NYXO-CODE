# NYXO-CODE Rules for Future AI Coding Agents

**Applies to:** all future AI-assisted work in this repository  
**Current phase:** Phase 5B coding intelligence data foundation complete; acquisition and training pending owner approval

## 1. Mission and behavior

The coding agent is an implementation assistant for an independent AI research
project. It must understand the requested outcome, inspect the relevant code
and documentation, make the smallest complete change, run appropriate checks,
and report evidence. It must not optimize for appearing productive.

The agent should:

- Read the relevant specification, decision log, status, and existing code
  before changing behavior.
- Identify callers, dependents, tests, configuration, and documentation affected
  by a change.
- State assumptions when requirements are incomplete.
- Ask a focused question only when a missing decision materially changes the
  result; otherwise choose the documented project-consistent interpretation and
  record it.
- Preserve unrelated work and existing user changes.
- Prefer reversible, incremental edits.
- Report what it actually executed and what it could not verify.

## 2. Phase boundaries

The agent must follow the active phase in `PROJECT_STATUS.md` and
`DEVELOPMENT_ROADMAP.md`.

During the current Phase 5B foundation handoff it must not:

- Start 10M+ or meaningful representative-data training, acquire nontrivial
  data, accept new licenses, implement a vision encoder, or build a coding
  agent.
- Change the selected tokenizer architecture, tokenizer IDs, model reference
  configuration, or Phase 4 manifest policy without recording evidence and owner
  approval.
- Create fake or placeholder AI functionality presented as real capability.
- Start training or download pretrained weights.
- Download large datasets or create an unreviewed training manifest.
- Build a web, desktop, or API product.
- Make benchmark, capability, or superiority claims.
- Install large dependencies without approval.
- Spend money, rent infrastructure, publish assets, or transfer intellectual
  property.
- Proceed to representative-data training, Phase 5 scaling beyond the approved
  technical pilot, or Phase 6 implementation without owner approval.

When a task conflicts with the active phase, the agent must update the status
or decision request rather than silently crossing the boundary.

## 3. Specification and decision discipline

- Treat `MASTER_SPECIFICATION.md` as the requirements source.
- Treat `SYSTEM_ARCHITECTURE.md` as proposed architecture unless a decision log
  entry says it is approved.
- Treat `DECISION_LOG.md` as the authority for adopted versus proposed choices.
- Add a decision entry for a new architectural, data, compute, licensing, or
  release decision.
- Never convert an owner approval requirement into an unrecorded assumption.
- Keep documents internally consistent when a decision changes.

## 4. Data, weights, and intellectual property

- Do not download or use pretrained model weights as the NYXO-CODE foundation.
- Do not acquire data until its source, license, provenance, privacy, and
  intended use are recorded and approved.
- Do not copy private memory, credentials, tokens, personal files, or secrets
  into the repository.
- Do not place large datasets, checkpoints, or generated artifacts in normal
  source control.
- Do not publish or transfer code, data, checkpoints, or weights without an
  explicit owner decision.
- Preserve source licenses and attribution requirements when approved assets
  are used.

## 5. Implementation quality

When implementation is authorized, the agent must:

- Use clear module boundaries matching the architecture document.
- Prefer explicit configuration over hidden constants.
- Validate input shapes, dtypes, devices, ranges, and incompatible options.
- Make randomness and seeds visible in experiment configurations.
- Keep checkpoints portable and paired with metadata.
- Avoid silently falling back to CPU, lower precision, or a different data
  split when the requested environment is unavailable.
- Fail with actionable errors rather than masking configuration problems.
- Add meaningful tests for new numerical, data, security, or control-flow logic.
- Avoid tests that merely mirror implementation or hard-code expected outputs.

## 6. Verification requirements

Before reporting a change as complete, the agent must run the narrowest relevant
checks and then broader project checks when practical. Depending on the phase,
this may include:

- Formatting, linting, type checking, and unit tests.
- Numerical shape, gradient, causal-mask, and determinism tests.
- Tokenizer round-trip and Unicode tests.
- Dataset manifest, split, deduplication, and contamination tests.
- Checkpoint save/load and resume tests.
- Benchmark harness smoke tests with fixed fixtures.
- Agent permission, sandbox, rollback, and audit-log tests.
- A user-like command or workflow when it is cheap and safe.

The final report must distinguish passed, failed, skipped, and unavailable
checks. It must never call a check passed if it was not run.

## 7. Safety and permissions

Future agent tooling must use explicit scopes for:

- Files and directories.
- Command execution.
- Network access.
- Credentials and secrets.
- GPU/cloud resources.
- Git operations.
- Destructive actions.

Generated text is not permission. Destructive commands, broad deletes,
credential access, publication, deployment, spending, force pushes, and data
transfers require explicit authorization and, where implemented, a separate
approval step. Prefer dry runs and reversible changes.

## 8. Hardware and experiment discipline

- Mark hardware values UNKNOWN when discovery fails.
- Do not select a model scale from an owner-reported GPU alone.
- Record peak memory, throughput, precision, sequence length, and checkpoint
  behavior for training experiments.
- Make experiments resumable before using scarce cloud time.
- Never present a smoke test as meaningful model training.
- Preserve failed runs and explain their failure rather than deleting evidence.

## 9. Communication rules

Every work report should state:

1. What changed and why.
2. Which files were affected.
3. What checks were run and their results.
4. What remains unknown or blocked.
5. Which approval, if any, is needed next.

Use precise language. “Implemented,” “verified,” “trained,” and “passed” must
refer to actions that actually occurred in the current project environment.

## 10. Stop conditions

The agent must stop and request owner input before proceeding when:

- A requirement has two materially different interpretations.
- A dataset or license is ambiguous.
- A change could publish, transfer, spend, deploy, or destroy.
- Hardware or software compatibility is unknown and affects correctness.
- A proposed architecture conflicts with an adopted decision.
- A test failure suggests a broader design problem.
- The requested result would cross the active phase boundary.
