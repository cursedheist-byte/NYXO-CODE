# Phase 7 — Python Specialization Cycle 1 Report

Date: 2026-11-07
Model: NYXO-CODE 6.9M (6,901,760 parameters, 6 layers / 4 heads / hidden 256, context 256)
Tokenizer: `phase7_byte_level_bpe_8k_v1` (vocab 8192)
Dataset: `nyxo-code-python-curriculum-v1`, dataset_id `845541c81fa0af82c181f0b72b393a6a`
Run: `phase7-python-cycle1-24de30c9f67d`

## 1. What was trained

- Initialisation: `phase7-cycle4-8k-d7dc30e64d3d/checkpoint_best_step_00016674.pt`
  (Phase 7 pretrained weights only; no external pretrained model).
- Dataset: 62,984 train / 4,292 validation records, 6,490,725 train tokens.
  Mixture: instruction 0.50, continuation 0.25, code 0.25.
- Objective: prompt-masked next-token prediction. Targets before the first response
  token are replaced with PAD; exactly one EOS closes each response.
- Schedule: 4,000 planned steps, batch 24, lr 5e-4 with 150-step warmup, AdamW
  (wd 0.01), grad-norm 1.0, seed 9091. Early stopping: patience 3, min_delta 0.001.
- Result: stopped at step 2,500 (`validation_plateau`). Best validation loss
  **2.702755** at step 1,000. Validation losses: 2.745264 (500), 2.702755 (1000),
  2.711820 (1500), 2.702152 (2000), 2.712806 (2500).
- Checkpoints: best@1000 `6069576cc4459d3f9e31210bb02a29f8dd151b25755a80e9497c355cfcda8f00`,
  final@2500 `eec4b3f2d63766ef8a421fec733cdc397304fac059ac96fd0230ffe3ddd85ea2`.
- Training time 153.67 s at ~1.9–4.2 GB VRAM.

## 2. Benchmark independence fix

The v1 benchmark had seven tasks whose expected solution was identical to a
curriculum record (`add`, `average`, `reverse`, `celsius_to_fahrenheit`,
`factorial`, `digit_sum`, `Animal/Dog`, `safe_divide`). One of them (`add`) had
landed in the curriculum **validation** split, which is why the earlier
train-only overlap scan reported six.

`scripts/check_python_benchmark_independence.py` now scans both splits for exact
response matches and prompt matches. Benchmark **v2** replaces all of those tasks
(subtract, median, fahrenheit_to_celsius, normalize_whitespace, sum_list, power,
Book, safe_index). Final check:

```
{"passed": true, "exact_response_matches": 0, "instruction_prompt_matches": 0}
```

39 tasks / 17 categories, all expected answers pass `ast.parse`.

## 3. Results (39 tasks, greedy decoding, max 120 new tokens)

| Checkpoint | BOS | Non-empty | Syntax | Expected contained | Immediate EOS | Repetition-free |
|---|---|---:|---:|---:|---:|---:|
| Cycle 3 final | no | 39/39 (100%) | 5/39 (12.8%) | 0/39 | 0.0% | 92.3% |
| Cycle 4 best | no | 37/39 (94.9%) | 19/39 (48.7%) | 0/39 | 5.1% | 30.8% |
| Cycle 4 final | no | 37/39 (94.9%) | 22/39 (56.4%) | 0/39 | 5.1% | 53.8% |
| Python cycle 1 best | no | 38/39 (97.4%) | 21/39 (53.8%) | 0/39 | 2.6% | 61.5% |
| Python cycle 1 final | no | 39/39 (100%) | 21/39 (53.8%) | 0/39 | 0.0% | 79.5% |
| Cycle 3 final | yes | 38/39 (97.4%) | 2/39 (5.1%) | 0/39 | 2.6% | 92.3% |
| Cycle 4 best | yes | 37/39 (94.9%) | 4/39 (10.3%) | 0/39 | 5.1% | 56.4% |
| Cycle 4 final | yes | 38/39 (97.4%) | 10/39 (25.6%) | 0/39 | 2.6% | 56.4% |
| **Python cycle 1 best** | **yes** | **39/39 (100%)** | **26/39 (66.7%)** | **0/39** | **0.0%** | **76.9%** |
| Python cycle 1 final | yes | 39/39 (100%) | 25/39 (64.1%) | 0/39 | 0.0% | 69.2% |

Functional pass rate: **unavailable** — no isolated sandbox is installed and
generated code is never executed on the host. `functional_pass_rate = null`,
reason `no_isolated_sandbox`.

Mean completion length for the best Python checkpoint with BOS: 53.41 tokens.
Mean EOS probability at the stop position: 0.0085.

### Decoding sweep on Python cycle 1 best (BOS)

| Repetition penalty | Syntax | Non-empty | Repetition-free | Mean tokens |
|---|---:|---:|---:|---:|
| 1.0 | 26/39 (66.7%) | 100% | 76.9% | 53.4 |
| 1.1 | 28/39 (71.8%) | 100% | 87.2% | 41.0 |
| 1.2 | 26/39 (66.7%) | 100% | 82.1% | 40.3 |

Repetition penalty 1.1 is the best decoding point so far but does not change
semantic correctness (0/39 expected matches at all three settings).

### In-distribution curriculum probe (60 validation instruction records)

The probe uses prompts/answers from the curriculum **validation** split (never
trained on) with the same template, BOS, and penalty 1.1:

| Checkpoint | Non-empty | Syntax | Expected contained |
|---|---:|---:|---:|
| best@1000 | 100% | 40/60 (66.7%) | 0/60 |
| final@2500 | 100% | 45/60 (75.0%) | 0/60 |

The model fails to reproduce even same-distribution validation answers. Example:
for `Write a Python function Main that run the stats counter.` it emits
`def Main(): """Run the stats counter.""" return Main()`. This rules out
benchmark overfitting as the main cause and points to capacity/optimisation.

### Per-category syntax (Python cycle 1 best, BOS)

| Category | Syntax |
|---|---:|
| arithmetic_strings | 3/3 |
| recursion | 2/2 |
| classes_oop | 2/2 |
| exception_handling | 2/2 |
| refactoring | 2/2 |
| stdlib | 2/2 |
| type_hints | 2/2 |
| basic_functions | 2/3 |
| conditions_loops | 2/3 |
| lists_dicts | 2/3 |
| natural_language_instructions | 2/3 |
| algorithms | 1/2 |
| async_python | 1/2 |
| file_handling | 1/2 |
| debugging | 0/2 |
| multi_file_projects | 0/2 |
| unit_tests | 0/2 |

## 4. Observed failure modes

1. **Semantic substitution, not implementation.** The model produces
   correctly shaped Python with the right function name but wrong bodies:
   `def subtract(a, b): return a.subtract(b, b)`,
   `def fizzbuzz(n): return fizzbuzz(n)`.
2. **Self-recursion loops** where an iterative answer was expected
   (`sum_list(numbers) -> sum_list(numbers)`).
3. **Sourced-data drift**: docstring templates, Django imports and HTML `<div>`
   runs appear in responses (e.g. `BookWithTitle(models.Model)` for a plain
   `Book` task, HTML noise for `unique(items)`).
4. **Low EOS confidence**: mean EOS probability 0.0085; several responses run to
   the 120-token cap and then repeat lines (e.g. `fahrenheit = fahrenheit` ×17).
5. **Zero exact matches** across all checkpoints and both decodings.

## 5. Interpretation

The curriculum did what it was designed to do at the surface level: it moved the
model from multi-language/JS-leaking output (Cycle 4: 10.3% syntax with BOS) to
consistently Python-shaped output (66.7% syntax) with no immediate-EOS
regression and better repetition. It did **not** teach correct implementations.
The in-distribution probe (0/60 expected matches) shows this is not a benchmark
generalisation artefact. The evidence points to:

- **Model capacity / optimisation**: the 6.9M model learns Python surface syntax
  and docstring style but not task-level synthesis. Mixed validation loss
  plateaued at 2.70 while train loss was still falling (1.30 at stop), and
  instruction-only training loss was not tracked, so the early stop fired on a
  signal dominated by raw-code entropy.
- **Data dilution**: 424 authored records and 2,051 docstring-derived
  instructions against ~60k repository units; instruction share was 50% of
  samples but drawn from a very small, repeated pool.

No gate is met (syntax 66.7% vs ≥90%, adherence/contained 0% vs ≥80%, functional
unavailable). Cycle 1 is therefore **not promoted** as a capability milestone;
the checkpoint is preserved for comparison.

## 6. Cycle 2 experiment (running)

Changes made from cycle 1, each with a measured reason:

1. Dataset `nyxo-code-python-curriculum-v1-r1`: tokenizer round-trip filtering
   added. Result: 62,978 train / 4,292 validation, 6,489,837 train tokens.
   Diagnostic passes with 0 train failures, 0 validation failures, 0 sample
   overlap, 0 shared text, 0 benchmark overlap. Dataset id `2d9041ba858aa24c2fcf1b1de726e3a3`.
2. Checkpoint selection switched to **instruction-only validation loss**
   (mixed loss still logged). Cycle 1 stopped at step 2,500 on a mixed signal
   while instruction behaviour was still improving.
3. Longer, lower-LR schedule: 12,000 steps, lr 2.5e-4, cosine decay, warmup 200,
   patience 4, init from cycle 1 final.
4. Mixture shifted slightly toward code: instruction 0.50, continuation 0.20,
   code 0.30 (continuation data was the least useful and most repetitive pool).

Benchmark v2 remains frozen; no task or expected answer changed between cycle 1
and cycle 2.

## 7. Cycle 2 result (completed)

Run `phase7-python-cycle2-instruction-selection-0276e6ca5e10`, dataset r1,
init from cycle 1 final. Stopped at step 5,000 (`validation_plateau`).

| Step | Mixed val loss | Instruction val loss |
|---|---:|---:|
| 1000 | 2.734041 | **1.557288** (best) |
| 2000 | 2.754383 | 1.571671 |
| 3000 | 2.755306 | 1.588752 |
| 4000 | 2.741936 | 1.594883 |
| 5000 | 2.755130 | 1.610013 |

Instruction validation loss rose monotonically after step 1,000 — the 6.9M model
overfits the small instruction pool (2,427 train records) instead of learning to
solve new tasks. Benchmark v2 (BOS, penalty 1.1):

| Checkpoint | Non-empty | Syntax | Contained | Immediate EOS |
|---|---:|---:|---:|---:|
| Cycle 2 best@1000 | 38/39 (97.4%) | 24/39 (61.5%) | 1/39 (2.6%) | 1/39 (2.6%) |
| Cycle 2 final@5000 | 38/39 (97.4%) | 22/39 (56.4%) | 1/39 (2.6%) | 1/39 (2.6%) |
| Cycle 1 best (current best) | 39/39 (100%) | 28/39 (71.8%) | 0/39 | 0/39 |

In-distribution probe for cycle 2 best: syntax 41/60 (68.3%), contained 0/60.
The single benchmark hit is `py-basic-002` (multiply). Cycle 2 is a **regression**
on syntax and is not promoted; cycle 1 best remains the best checkpoint.

### Two-cycle conclusion

Both cycles hit the same wall: syntax 56–72%, zero-to-negligible exact matches,
instruction validation loss turning upward within one epoch. Data cleaning,
selection-signal correction, lower LR and a longer schedule did not move
semantics. The binding constraint is the 6.9M-parameter model, which was sized
for the earlier multi-language continuation objective, not for task-level Python
synthesis.
