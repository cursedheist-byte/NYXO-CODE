# Phase 7 — Python-First Baseline Report

Date: 2026-11-07
Suite: `phase7-python-benchmark-v1` (39 tasks, 17 categories, authored for this program)
Results: `docs/evaluation/phase7_python_benchmark_results.json`

## Purpose

The strategy changed to Python-first specialization. Before any Python training,
the existing checkpoints were measured on an independent Python benchmark so the
new curriculum has a real baseline. This is not a claim of capability; it is a
measurement of the current multilingual checkpoints on Python tasks.

## Method

- Decoding: greedy (temperature 0), no BOS, repetition penalty 1.0, EOS stop,
  budget `min(120, 255 - prompt_tokens)`.
- Syntax: `ast.parse` only. For instruction tasks the completion is parsed; for
  completion tasks `prompt + completion` is parsed.
- Expected code: whitespace-normalised containment, first-line match, exact match.
- **Functional pass rate: unavailable.** No Docker/WSL sandbox is installed, and
  generated code is never executed on the Windows host. Reported as `null` with
  reason `no_isolated_sandbox`, not as 0%.
- Denominators are printed for every metric; `39 / 39` tasks unless stated.

## Results

| Checkpoint | SHA-256 (16) | Non-empty | Syntax | Expected contained | Immediate EOS | Repetition-free | Mean tokens |
|---|---|---|---|---|---|---|---|
| Cycle 4 best (step 16,674) | `57c83f5b9e9f60cd` | 94.87% | 43.59% | 0.00% | 5.13% | 30.77% | 92.31 |
| Cycle 4 final | `94721500d919f296` | 94.87% | 53.85% | 0.00% | 5.13% | 58.97% | 82.28 |
| Cycle 3 final (reference) | `0333c12deb6e7fb6` | 100.00% | 12.82% | 0.00% | 0.00% | 92.31% | 68.21 |

Cycle 4 improves syntax over Cycle 3 (+30.8 / +41.0 points) but produces
degenerate text on several tasks. Cycle 3 never emits EOS early but almost never
produces valid Python.

Per-category syntax (Cycle 4 final, tasks per category in brackets):

| Category | Tasks | Syntax | Expected contained |
|---|---|---|---|
| basic_functions | 3 | 33.3% | 0% |
| arithmetic_strings | 3 | 0% | 0% |
| lists_dicts | 3 | 66.7% | 0% |
| conditions_loops | 3 | 66.7% | 0% |
| recursion | 2 | 50.0% | 0% |
| algorithms | 2 | 0% | 0% |
| classes_oop | 2 | 50.0% | 0% |
| exception_handling | 2 | 100% | 0% |
| file_handling | 2 | 50.0% | 0% |
| stdlib | 2 | 100% | 0% |
| type_hints | 2 | 50.0% | 0% |
| async_python | 2 | 100% | 0% |
| debugging | 2 | 100% | 0% |
| refactoring | 2 | 100% | 0% |
| unit_tests | 2 | 0% | 0% |
| multi_file_projects | 2 | 100% | 0% |
| natural_language_instructions | 3 | 0% | 0% |

## Observed failure modes

1. **Looping on boilerplate.** Example `py-basic-002` produced `## Prokhoot`
   repeated for the whole budget; `py-basic-001` produced `## Props` plus a
   fragment of a `get_lines` method. Repeated-line rate averages 0.44 (Cycle 4
   best) and 0.23 (final) versus 0.06 for Cycle 3.
2. **Language leakage.** `py-cond-003` produced JavaScript/TypeScript syntax
   (`{ offset: number; ... } => { ... const offset = this.offset + ...`).
   The pretraining corpus is multilingual, so Python prompts do not constrain
   the output language.
3. **Template out-of-distribution.** The benchmark uses the
   `### Instruction: / ### Input: / ### Response:` template, which was not part
   of corpus v3 pretraining. The model treats it as ordinary text.
4. **No EOS discipline.** 5.13% of tasks emit EOS as the first token, and
   completions do not reliably end at a complete unit.
5. **Zero exact or contained matches.** No task produced the expected
   implementation in the expected whitespace-normalised form.

## Interpretation

The Cycle 4 checkpoint has learned Python syntax fragments from unit-level
pretraining, but it has no instruction-following behaviour, no Python-only
output constraint, and no stable termination. The gaps this implies for the
Python curriculum are exactly the ones the owner specified: instruction→code
pairs, complete-function targets, debugging pairs, test-writing data, and
continuation training with prompt masking.

The baseline is deliberately measured on the pre-specialisation checkpoints.
It will be re-measured after the first Python curriculum cycle, on the same
frozen suite, with the same decoding settings.

## Limitations

- 39 tasks is a small suite. Per-category counts are 2–3 tasks, so category
  rates are indicative, not precise. The suite will be expanded before any
  mastery claim.
- No functional execution; correctness is judged only by exact/contained match
  and syntax validity.
- Greedy decoding only; no sampling or reranking.
