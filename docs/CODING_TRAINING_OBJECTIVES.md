# Coding Training Objectives

Future training is staged because next-token prediction, while useful for code
syntax and sequence structure, does not by itself guarantee instruction
following, clarification behavior, functional correctness, or repository-level
engineering.

## Stage A — language-model pretraining

Learn programming-language regularities, syntax, formatting, identifiers,
documentation relationships, and ordinary technical text. Use a provenance-
controlled causal language-model objective and hold out source/repository groups
for validation. Track token distribution and contamination.

## Stage B — coding-focused training

Increase coverage of generation, completion, debugging, explanation, refactoring,
testing, APIs, databases, UI, configuration, and language-specific patterns.
Use task-aware formatting and executable checks where possible. Keep code and
instruction proportions empirical until an approved corpus is measured.

## Stage C — instruction training

Teach intent extraction, constraints, explicit-vs-assumed separation,
clarification decisions, structured requirements, and instruction-to-code
planning. Multi-turn records should preserve conversation state and should not
reward confident invention of missing requirements.

## Stage D — software-engineering training

Use repository-grouped examples for dependencies, multi-file consistency,
architecture, build/test failures, API contracts, database integration, and
cross-file changes. Evaluate patches and tests, not prose plausibility alone.

## Stage E — quality refinement

Use reviewed examples and hard failures to improve correctness, edge cases,
regression prevention, uncertainty, and clarification quality. Preference or
ranking data may be considered only after provenance and reviewer agreement are
available; it is not assumed in Phase 5B.

## Objective separation and gates

Keep pretraining, coding, instruction, repository, and evaluation-only records
logically separable so ablations remain interpretable. Each future stage needs a
manifest, measurable stop criteria, baseline comparison, and owner approval.
No training stage is started by Phase 5B.
