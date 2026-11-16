# Coding Training Strategy

**Date:** 2026-11-05
**Status:** plan only. No production training has been started.

---

## 1. Constraints that shape the plan

- Consumer hardware: one RTX 5070 with 11.94 GiB usable VRAM and 24 GiB system
  RAM. The active model is a 4,935,680-parameter decoder-only transformer with a
  256-token context and a 512-token vocabulary.
- The historical corpus is 1,050 records / 152,523 tokens. It is far too small
  for capability and produced 0% exact match and 11.11% syntax validity.
- The repository corpus is raw source, documentation, tests and configuration.
  It contains no genuine instruction/response pairs. Instruction tuning cannot
  be claimed until such data is separately licensed and approved.
- The 512-token tokenizer compresses code at roughly 1.47 characters per token,
  so the 256-token context holds only about 370 characters of source.
- Every generated-code evaluation is non-executing: there is no sandbox, so
  unit-test pass rate is unmeasured.

## 2. Staged plan

### Stage 0 — Preflight (complete, awaiting approval)

- Corpus v2 built: 196,200 records / 32,327,742 tokens, exact 80/10/10 split,
  whole-repository isolation.
- Tokenizers compared on the representative corpus; active tokenizer unchanged.
- Independent read-only batch/split/tokenizer validation passed with zero
  optimizer steps.
- Exact proposed run recorded in `docs/TRAINING_PREFLIGHT.md`.

Exit criteria: all reports exist with measured values; dataset is `ready`, not
frozen; tokenizer decision is explicit (no replacement); owner approves freezing
and the exact training configuration. The mission stops here.

### Stage 1 — Code base pretraining (first authorised run)

Objective: next-token prediction on the code corpus to learn syntax, identifiers,
indentation, API shapes and common patterns.

Data: the training split of the new coding corpus, restricted to samples that
fit the active model context. Documentation and test samples may be mixed in,
but their proportions must be reported.

Configuration to be proposed (not started; exact values in
`docs/TRAINING_PREFLIGHT.md`):

- model: `configs/model/phase5a_5m.json` (4,935,680 parameters) unless the owner
  approves a different shape,
- precision: FP32 (no bf16 autocast implementation exists),
- optimiser: AdamW, weight decay 0.01, gradient clipping 1.0,
- batch: 16 with gradient accumulation 2 (effective 32 samples),
- learning rate: 3e-4 with 200 warmup steps then linear decay (the supported
  scheduler), not a cosine schedule,
- context: 256 tokens (hard model limit),
- checkpoints: every 250 updates, rolling last 3 plus a final checkpoint, each
  with SHA-256,
- evaluation: validation loss on held-out repositories only; syntax check
  without executing generated code.

Stop criteria: validation loss plateaus, NaN/Inf, VRAM or RAM threshold reached,
or owner cancellation.

### Stage 2 — Code understanding

Objective: map natural-language questions to code explanations and vice versa.

Data support: documentation plus code/doc pairs mined within the same repository
(file + its README section) can support a *pretraining-style* mixture. Genuine
instruction pairs are still absent. This stage cannot begin until a licensed
instruction dataset is approved.

### Stage 3 — Instruction tuning

Objective: follow explicit coding instructions.

Data support: none in the current acquisition. Repository code is not an
instruction/response pair. Category `instruction_training` is therefore empty.
Fabricating pairs from raw files is prohibited. This stage is blocked on data.

### Stage 4 — Debugging and software engineering

Objective: diagnose failing code, propose patches, write tests.

Data support: tests and CI configuration exist, but they are not (buggy code,
fix, explanation) triples. Creating such triples from test failures requires
executing untrusted code, which is currently prohibited. This stage is blocked
on a sandbox and an approved pair-generation process.

## 3. Data mixture policy

- Never mix evaluation fixtures into training. Fixture hashes are excluded at
  build time.
- Keep related files and duplicate groups within one split; enforce whole-repository
  isolation so validation/test repositories never appear in training.
- Report language, category, content-type and per-source token counts. Do not
  let one repository dominate silently.
- Avoid repeating epochs by default. If the corpus is smaller than the token
  budget, report the epoch count instead of hiding it.

## 4. Evaluation gates

Before any checkpoint can be promoted:

1. Validation loss must not regress by more than 2% versus the recorded baseline.
2. Syntax rate on `core_v1` must reach at least 80%.
3. Exact match must not fall below baseline (currently 0%).
4. Unit-test pass rate may only be reported once a resource-limited sandbox
   exists; until then it stays `null`.
5. The checkpoint must be evaluated on the identical fixture file (hash checked).

The historical Phase 5A model fails gates 2–3. Lower loss alone is not progress.

## 5. Tokenizer decision dependency

The 512-token vocabulary wastes context. A larger vocabulary may improve
characters-per-token, but it increases embedding parameters (`V × 256` with tied
embeddings): 8K adds ≈1.97M parameters, 16K adds ≈4.06M, 24K ≈6.16M, 32K ≈8.26M
over the 512 baseline. With a fixed ~5M budget, a larger vocabulary requires
reducing depth or width, or accepting a larger model.

No tokenizer may be replaced without an owner decision after the measured
comparison. If a new vocabulary is approved, a new model configuration and new
checkpoints are required; existing checkpoints must never be loaded into an
incompatible vocabulary.

## 6. Explicit non-goals

- No production-scale foundation-model training on this hardware.
- No claim of coding capability from loss values.
- No execution of imported or generated code on the host.
- No automatic checkpoint promotion or deletion.
- No instruction tuning without genuine, licensed pairs.
