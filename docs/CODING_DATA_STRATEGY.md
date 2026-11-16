# NYXO-CODE Coding Data Strategy

This is a design for future approved data, not an acquisition authorization.
Phase 5 acquired no external data and uses only the original synthetic fixture
for infrastructure checks.

## Proposed mixture

| Category | Future sample structure | Quality requirements | Rights/privacy | Evaluation value and risks |
| --- | --- | --- | --- | --- |
| Source code | source text + language + file path role + build context | parses or records why it does not; preserves formatting | permissive, reviewed license; remove secrets and personal data | syntax/completion; language imbalance and boilerplate risk |
| Code completion | prefix, optional suffix, context files, target span | exact source boundaries and leakage checks | source rights and benchmark separation | completion and context use; memorization risk |
| Instructions to code | instruction, constraints, expected files/tests | requirements are explicit and executable where possible | authored or approved source | intent-to-implementation; synthetic-style bias |
| Debugging | failing code, error/log, diagnosis, patch, tests | failure is reproducible and patch is checked | provenance for code/logs; redact paths/secrets | root-cause and repair; label leakage |
| Explanation | code, audience, explanation, questions | technically accurate and level-labeled | author/license review | code understanding; verbosity/style bias |
| Refactoring | before/after, constraints, tests, rationale | behavior-preserving tests and diff trace | source and contributor rights | maintenance and regression safety |
| Testing | implementation, test request, tests, result | deterministic test environment | rights for code and dependencies | verification behavior; framework imbalance |
| API/database | schema, contract, query/code, expected result | executable validation and versioned dependencies | documentation/license review | practical engineering; stale APIs |
| Repository context | manifest, related files, task, patch/test result | dependency graph and split-level leakage control | repository license and privacy review | multi-file consistency; expensive storage |
| Architecture/design | requirement, alternatives, decision, diagrams-as-text | constraints and tradeoffs are explicit | authored/licensed material | planning/reasoning; subjective labels |
| Multilingual instructions | original instruction, language labels, code/context, answer | native review or documented uncertainty | rights and privacy equivalent to English | English/Hindi/Hinglish intent; imbalance and translation artifacts |

## Coverage priorities

The initial mixture should intentionally cover Python, JavaScript, TypeScript,
C, C++, C#, Java, Rust, Go, HTML, CSS, SQL, shell, JSON, YAML, and Markdown.
Instruction slices should include English, Hindi, Hinglish, Romanized Hindi,
Devanagari, spelling variation, incomplete requests, and clarification-needed
cases. Code and natural-language portions must retain exact whitespace and
Unicode.

## Provenance contract

Every source requires a stable locator, snapshot, license record, acquisition
date, content hash, privacy review, transformation version, exclusion reason,
and owner approval. Every generated example must point to its source records.
No unclear license enters an approved manifest.

## Data balance and quality

Mixture weights must be measured from the approved corpus, not guessed from the
language list. Track bytes, tokens, samples, languages, task categories,
difficulty, file sizes, and duplicate groups. Split by source and related
repository where possible. Keep final evaluation samples outside training and
prompt-tuning data.
