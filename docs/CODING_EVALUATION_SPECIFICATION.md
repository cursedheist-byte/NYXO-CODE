# Coding Evaluation Specification

## Evaluation layers

| Layer | Task examples | Preferred evidence |
| --- | --- | --- |
| Understanding | intent, requirements, ambiguity, clarification | structured field scoring |
| Multilingual understanding | Hindi, Hinglish, Devanagari, mixed terminology | native/reviewer assessment plus structure |
| Generation | functions, APIs, scripts, configs | syntax and hidden/executable tests |
| Completion | source prefix and target span | exact continuation and syntax |
| Debugging | error/log to diagnosis and patch | before/after regression tests |
| Explanation | trace, dependencies, edge cases | factual rubric with code references |
| Refactoring | behavior-preserving change | tests, diff, and constraint checks |
| Repository engineering | multi-file/API/database/frontend coordination | repository test suite and consistency |
| Efficiency | latency, memory, throughput, checkpoint | environment and configuration record |

## Implemented task contract

`src.evaluation.EvaluationTask` is version 1. It requires an evaluation-only
flag, test split, task identity, prompt, source/license references, content hash,
evaluation version, checker, and optional expected output. The implemented
runner records the full prompt, generated output, deterministic decoding,
elapsed time, pass/fail result, and failure category.

Available lightweight checkers are `exact_match`, `contains` on the generated
continuation, `non_empty`, `python_syntax`, and `manual_review`. The baseline
uses continuation-only checks so words already present in a prompt cannot create
false passes. More executable language/repository adapters require approved
fixtures and isolated toolchains.

## Leakage and test protection

Evaluation tasks require separate IDs and content hashes. The separation helper
checks exact and near-duplicate content against training records. Repository
examples should remain grouped by source. Final-test records must remain outside
training and prompt tuning, and their manifest should be immutable.

## Reporting contract

Every result must include checkpoint hash and size, model configuration and
parameter count, tokenizer version and artifact ID, prompt, task/evaluation
version, decoding settings, output, checker, failure category, hardware, and
contamination status. Aggregate pass rates are not capability claims without a
representative set and appropriate uncertainty/context.
