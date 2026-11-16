# NYXO-CODE Phase 5B Coding Data Strategy

**Status:** Foundation implemented; representative-data acquisition blocked on
owner approval.  
**Scope:** Schema, provenance, quality, evaluation, and planning infrastructure
only. No external data was acquired.

## Objective

Phase 5B prepares NYXO-CODE for coding-specialized training. The data plan
optimizes for instruction understanding, programming correctness, debugging,
and software-engineering context rather than generic conversation. Every future
record must preserve what the user asked, what context was available, what was
produced, how correctness was checked, and where the material came from.

## Coding taxonomy

| Logical collection | Task coverage | Evidence expected |
| --- | --- | --- |
| Programming fundamentals | syntax, data structures, algorithms, modules, files, errors | executable or reviewed answer |
| Code generation | functions, classes, scripts, APIs, databases, UI, configuration | tests, parser, or expert review |
| Code completion | prefix, target span, surrounding files | source-boundary and exact continuation checks |
| Debugging | errors, logs, root cause, patch, regression | failing fixture becomes passing fixture |
| Code understanding | explanation, trace, dependencies, edge cases | factual rubric and code references |
| Refactoring/optimization | readability, duplication, complexity, error handling | behavior-preserving tests and diff |
| Software engineering | architecture, APIs, auth, databases, testing, deployment | contract, integration, or architecture checks |
| Repository engineering | multi-file changes, builds, configuration, dependency graph | repository-level tests and consistency checks |
| UI/web development | HTML, CSS, JS/TS, React, responsive/component tasks | browser-independent structural checks where possible |
| Instruction understanding | intent, constraints, assumptions, missing information | structured extraction and clarification decision |
| Requirement analysis | vague request to explicit requirements and open decisions | explicit-vs-assumed scoring |
| Multilingual instruction | Hindi, Hinglish, Romanized Hindi, Devanagari, code switching | language-specific review and task scoring |
| Evaluation-only | protected validation and final-test records | never enters training manifests |

The implementation exposes these as versioned category values in
`src/training/data/coding.py`. The categories are logical collections; they do
not authorize ten separate downloads.

## Language coverage

The language registry covers Python, JavaScript, TypeScript, C, C++, C#, Java,
Rust, Go, HTML, CSS, SQL, Shell, JSON, YAML, and Markdown. English, Hindi,
Hinglish, Romanized Hindi, Devanagari, informal wording, spelling variation,
incomplete requests, and mixed-script instructions are tracked in the separate
`language` field. Language proportions remain undecided until representative,
rights-cleared data is measured.

## Future mixture policy

The collections may be combined in staged mixtures, but no percentages are
finalized. First measure samples, bytes, tokens, language, task category,
difficulty, duplicate groups, source concentration, and executable quality.
Keep evaluation-only data outside training and prompt-tuning paths. Repository
records remain grouped by repository/source during splitting.

## Approval gates

Before any nontrivial corpus enters training, the owner must approve the source
register, licenses, privacy review, deduplication/contamination report,
preprocessing version, immutable split, tokenizer experiment, mixture, compute
budget, and pilot stop criteria. Phase 5B creates no acquisition authorization.
