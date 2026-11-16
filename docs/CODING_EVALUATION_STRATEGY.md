# NYXO-CODE Coding Evaluation Strategy

## Evaluation layers

| Layer | Measurement | Required evidence |
| --- | --- | --- |
| Syntax | parser/compiler acceptance by language | isolated deterministic toolchain |
| Functional correctness | executable unit/property tests | hidden tests and timeout policy |
| Completion | prefix-to-valid-continuation tasks | source-disjoint test set |
| Debugging | failing fixture to passing patch | before/after tests and diff |
| Explanation | factual code explanation rubric | expert review and error categories |
| Refactoring | behavior-preserving transformation | regression tests and style checks |
| Instruction understanding | constraints, assumptions, plan, implementation | explicit-vs-assumed scoring |
| Ambiguity | clarification-needed versus proceed cases | decision-quality rubric |
| Hindi/Hinglish | native and mixed-language coding tasks | language-specific review |
| Context retention | multi-file constraints and dependencies | repository-disjoint tasks |
| Efficiency | tokens/s, memory, loss, checkpoint time | environment and config record |

## Dataset separation

Training, validation, development, and final test data require distinct source
and identity records. Exact and near-duplicate fingerprints must be checked
across partitions. Repository-level examples should remain grouped by source to
avoid file-level leakage. Benchmark adapters must record versions and conditions.

## Scoring discipline

Do not report a benchmark score without the model checkpoint, tokenizer version,
prompt/template, decoding settings, tool permissions, test version, timeout,
hardware, and contamination status. Training loss is a diagnostic, not a coding
ability score. Synthetic smoke fixtures may verify mechanics but cannot support
capability claims.

## Phase 5 evaluation order

For a future 5M/10M pilot, start with held-out synthetic execution tests only to
verify the harness, then use an owner-approved representative validation set.
Require regression comparisons against the previous checkpoint and report
failure categories, not only aggregate pass rates.
