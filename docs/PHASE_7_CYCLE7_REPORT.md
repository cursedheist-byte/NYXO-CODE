# Phase 7 Cycle 7 Report — continuation data and function-name adherence

Date: 2026-11-10
Checkpoint: `phase7-python-ift-v8-continuation-names-7b8180d3864e`
Resumed from: cycle-6 best `phase7-python-ift-v7-verified-tasks-6db541e923ed/checkpoint_best_step_00010000.pt`
(selection loss 1.060812 was the best usable value; see "Run interruption" below.)

## Objective

Cycle 6 ended with two measured defects that were independent of syntax:

1. **Completion mode emitted EOS immediately.** With the raw HumanEval prompt
   (no instruction template) the model produced zero tokens on 161 of 164 dev
   tasks, even though the prompt ends mid-function.
2. **Function names in instructions were ignored.** Seven benchmark tasks failed
   with `NameError` because the generated function used a different name than
   the prompt required.

Corpus v6 added 7,625 raw-prefix continuation pairs; corpus v7 added 3,442
name-adherence instruction variants on top of v6. Cycle 7 trained on v7 with
instruction 0.50 / continuation 0.20 / task_pairs 0.20 / code 0.10.

## Corpus v7

| Property | Value |
|---|---|
| Train records | 126,832 |
| Train tokens | 26,291,107 |
| Train sha256 | `e632833d11faeb376b3f386ac7406aaf89e1a00d2b1b64ef3875ab36d5ceacb6` |
| Validation | unchanged v4 split, 3,689 records, sha256 `f00ffbaa452a290f…` |
| Pools | code 68,623 · instruction 48,918 · continuation 7,625 · task_pairs 1,666 |
| New name variants | 2,647 instruction + 795 MBPP |
| Benchmark contamination | 0 (4-gram Jaccard ≥ 0.6, exact normalized match) |

## Run configuration

| Parameter | Value |
|---|---|
| Steps | 4,000 |
| Batch size | 16 |
| Learning rate | 1.5e-4, warmup 150, linear decay |
| Pool shares | instruction 0.50 / continuation 0.20 / task 0.20 / code 0.10 |
| Validation | every 500 steps, selection on instruction validation loss |
| Promoted checkpoints | step 500 loss 1.073314; step 1000 loss 1.060812; step 1500 loss 1.049071 (weights lost) |
| VRAM | 7,304 MB reserved at fraction 0.7 |
| Probe at every validation | non-empty 1.0, immediate EOS 0.0 |

## Run interruption

At step 1500 the validation pass attempted to save the new best checkpoint and
`torch.save` failed with `RuntimeError: ios_base::badbit set: iostream stream
error` while the system drive reported 99% full. The best-step-1500 file was
truncated at 251,117,568 of 356,252,035 bytes and `checkpoint_final.pt` at
49,152 bytes; both were verified unreadable and removed. The trainer exited.
Step-1000 state (`checkpoint_best_step_00001000.pt`,
`checkpoint_step_00001000.pt`, SHA-256 prefix `2690e5ab9b017cdd`) is intact and is
the checkpoint evaluated here. No historical checkpoint, dataset, tokenizer
artifact, or report was removed. Regenerable pip cache (548 MB) was purged to
recover space; free disk after cleanup: 8.8 GB.

## Results — held-out benchmark (39 tasks, greedy, penalty 1.1, BOS)

| Metric | Cycle 6 (v7 @10000) | Cycle 7 (v8 @1000) | Change |
|---|---|---|---|
| Non-empty | 100% | 100% | = |
| Substantive (>1 line) | 97.44% | 100% | +2.56 |
| Python syntax valid | 87.18% | **94.87%** | +7.69 |
| Expected solution contained | 0.00% | 0.00% | = |
| Exact match | 0.00% | 0.00% | = |
| Immediate EOS | 0.00% | 0.00% | = |
| Repetition-free tasks | 82.05% | 64.10% | −17.95 |
| Mean repeated-line rate | 3.21% | 6.77% | +3.56 |
| Mean completion tokens | 52.64 | 47.21 | −5.43 |
| **Functional pass (sandbox)** | **10.26%** (4/39) | **10.26%** (4/39) | = |

Functional failures: 30 test, 3 exec, 2 parse (cycle 6: 32 test, 1 exec, 3 parse).
Passing tasks: `py-basic-002`, `py-rec-001`, `py-debug-002`, `py-nl-001`.
`py-rec-001` and `py-nl-001` are new passes; `py-algo-001` regressed.

## Results — completion mode (164 HumanEval dev prompts, raw prefix)

The first run of this test passed the prompt verbatim. Its trailing newline is
tokenized as a standalone `\n`, which is the exact token that ends every training
record, so the model read the prompt as an end-of-record marker and emitted EOS.
Re-run with the trailing newline stripped before encoding (see "Harness fix"):

| Metric | Cycle 7, prompt verbatim | Cycle 7, trailing newline stripped |
|---|---|---|
| Zero-token outputs | 158/164 | **0/164** |
| Non-empty | 3.66% | **100%** |
| Mean completion tokens | 2.5 (median 0) | 58.4 (median 47.5) |
| Syntax valid (prompt + completion) | 96.95% (empty completions) | **82.93%** (real completions) |
| Functional pass | 0/164 | **4/164 (2.44%)** |

Passing tasks: `HumanEval_23`, `_28`, `_31`, `_35`. Failure stages: 130 test,
28 parse, 2 timeout. The continuation pool did fix completion behaviour; the
remaining 25-point syntax gap between instruction mode (94.87%) and completion
mode (82.93%) is the model's weaker raw-prefix formatting, not a data absence.

## Diagnosis — the standalone trailing newline

Direct next-token probes on the cycle-7 checkpoint:

| Prompt shape | P(EOS) |
|---|---|
| `def f(x):\n` | 0.004 |
| `import math\ndef f(x):\n` | 0.002 |
| `class A:\n` | 0.004 |
| `def f(x):\n    pass\n` | 0.999 |
| `def f(x):\n    """Return x."""\n` | 0.974 |
| `def f(x):\n    """Return x.\n\n    >>> f(1)\n    1\n    """\n` | 0.996 |
| HumanEval prompt (signature + docstring) | 0.981 |
| `def f(x):\n    """Return x."""` (no trailing newline) | 0.000 |

Every text in the corpus is written as `content.rstrip("\n") + "\n"` and then
encoded with BOS/EOS, so the last content token before EOS is always `\n`.
A prompt that ends in the same standalone `\n` token is therefore
indistinguishable from "end of record" and is assigned P(EOS) ≈ 0.98–0.999.

Training could not fix this: when a continuation prompt and its response are
tokenized together, the BPE tokenizer merges the prompt-final newline with the
first indentation character (`\n` + `    ` → `\n    `), so the standalone `\n`
never appears at a continuation boundary in training. The mismatch is a
template/tokenization alignment issue, not a shortage of continuation data.

### Harness fix

`scripts/evaluate_python_dev.py` and `scripts/evaluate_python_benchmark.py` now
strip trailing newline characters from completion-mode prompts before encoding
(the newline is whitespace and does not change the task). Generated continuations
are appended to the stripped prompt. This is recorded in both artifacts. The
verbatim-prompt results above are retained as `phase7_python_dev_v8_he_canonical.json`
for comparison.

## Continuation-share side effect

Cycle 8 (corpus v8, continuation share 0.45, resumed from cycle-7 step 1000,
stopped at step 2500 when the pagefile growth consumed the remaining disk):
benchmark syntax fell to 84.62% and functional pass to 2/39, while the three
completion-mode benchmark tasks all produced valid code for the first time.
Continuation-heavy fine-tuning trades instruction quality for completion
behaviour, so 0.45 is too high.

## Name adherence

Benchmark `NameError` count rose from 7 to 8. Inspected completions show the
name is not the only defect:

- `py-cond-001` generated `def fizzauzz(n): return n * (3*n + 1)`.
- `py-algo-002` generated `def add_sum(numbers, target)` and then referenced an
  undefined `nums`.
- `py-test-001` generated a class whose methods assert `a == b` on undefined
  names.

The 3,442 name-augmented records (2.6% of the corpus, 20% pool share × ~1,000
steps) did not change naming behaviour measurably. The semantic errors behind
these failures are not addressed by name augmentation at this scale.

## Decision

The completion-mode defect was a prompt/tokenization alignment bug in the
evaluation harness, not a training-data gap. After the fix the same checkpoint
answers all 164 HumanEval prompts with a median 47.5 tokens and passes 4, so the
continuation pool built in cycle 6/7 is doing its job.

The remaining gap is semantic: benchmark functional pass stays at 4/39, name
adherence is flat, and continuation-mode syntax (82.93%) trails instruction-mode
syntax (94.87%). Raising the continuation share to 0.45 (cycle 8) made this
worse for instructions, so the next cycle keeps a modest continuation share
(0.15–0.20) and spends its budget on execution-verified task pairs instead.

Success for the next cycle is measured, not assumed: benchmark functional pass
above 4/39 and instruction syntax at or above 94.87% with completion mode still
fully non-empty.

## Artifacts

- Corpus v7: `studio/workspace/datasets/nyxo-code-python-corpus-v7` (train sha256 `e632833d…`)
- Run: `studio/workspace/runs/phase7-python-ift-v8-continuation-names-7b8180d3864e`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v8_ift_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v8_ift_pen1p1_functional.json`
- HumanEval canonical: `docs/evaluation/phase7_python_dev_v8_he_canonical.json`
- Training log: `studio/workspace/cycle7_train.log`
