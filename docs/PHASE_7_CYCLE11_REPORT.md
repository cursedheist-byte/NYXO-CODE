# Phase 7 Cycle 11 Report — import and variable-name adherence data

Date: 2026-11-12
Run: `phase7-python-cycle11-adherence-data-f7d86aa4a3bd`
Resumed from: cycle-10 `checkpoint_best_step_00004000.pt` (SHA-256 prefix `5c811e9209a2e600`)

## Objective

Cycles 9–10 showed that behaviour-stating pairs move held-out results by one or
two tasks and that three more cycles of steps on the same mixture do not move the
frozen benchmark. The cycle-10 failure analysis named the concrete residue:
container/local names are not copied from the instruction, required imports are
missing, and long answers are truncated or non-terminating.

Cycle 11 tested one hypothesis:

> If training pairs state the *container variable name* and the *required
> imports*, and add short complete implementations that fit inside the response
> budget, then NameError and truncation failures fall and functional passes rise.

## Corpus v10

| Property | Value |
|---|---|
| Parent | corpus v9, carried forward byte-for-byte |
| Train records | 137,431 (v9: 136,922) |
| Train tokens | 28,286,306 |
| Train bytes / sha256 | 290,654,720 / `9b14add9a4be08348c300c006cfdb6c46971e63e4d2ee60166b908b5b6d8404a` |
| Validation | 3,689 records / 819,304 tokens, sha256 `f00ffbaa452a290f…` (unchanged) |
| Pools | instruction 48,918 · continuation 16,897 · code 68,623 · task_pairs 2,993 |
| New pairs | 509 |
| Benchmark contamination | 0 |

New records, all execution-verified and provenance-tagged:

| Kind | Count | What the instruction adds | Response |
|---|---:|---|---|
| `import_adherence` | 141 | "Import the modules you need." | verified MBPP code, unchanged |
| `variable_adherence` | 300 | "Use a local variable named `X`." (container name, len ≥ 4, used ≥ 2×) | verified MBPP code, unchanged |
| `authored_compact` | 68 | short tasks: 20 module-level naming, 19 required-import, 29 compact functions | authored solution, sandbox-verified |

Three candidates were rejected by the contamination check (two authored tasks
against `py-std-001` and `py-arith-002`, J = 0.6282 and 0.6134; one MBPP variant
against MBPP dev 595, J = 0.646) and were not added. MBPP 511–600 and HumanEval
remain excluded. Authored records use `LicenseRef-Authored-NYXO`; MBPP-derived
records carry CC-BY-4.0 and commit `0eebfd403ba438bfd14cb70b9b24a7745c997083`.

## Run configuration

| Parameter | Value |
|---|---|
| Parameters | 29,676,544 |
| Target global step | 5,000 (4,000 resumed + 1,000 new) |
| Batch size | 16 |
| Learning rate | effective 3.03e-5 at step 4,020, linear decay to 0 at 5,000 |
| Warmup | 150 |
| Pool shares | instruction 0.55 / continuation 0.15 / task_pairs 0.20 / code 0.10 |
| Validation | step 5,000 only; selection on instruction validation loss |
| Checkpoints | `checkpoint_best_step_00005000.pt`, `checkpoint_step_00005000.pt`, `checkpoint_final.pt` |
| Tokens seen (cumulative) | 19,071,773 |
| Train loss (last step) | 1.159848 |
| Validation loss / instruction validation loss | 1.407026 / 0.981555 |
| Probe | non-empty 1.0, immediate EOS 0.0, mean 60.5 tokens |
| VRAM | 6,144 MB reserved, 699–738 MB allocated |
| Duration | 245.51 s |

Checkpoint hashes:

- `checkpoint_best_step_00005000.pt` — `17683229037af6b3035bea175a62df76c6eca5bba00f13ea12148f7fd42fa82a`
- `checkpoint_step_00005000.pt` — `61b73e20aae6fd99750a457dc3da42b394d8dd4b805ac74c0eebb33832fd94da`
- `checkpoint_final.pt` — `89db23bd71c65d74549c44f926d3c5fa1bb450bde749acc715e67bf1e96ce5f1`

### Launch defects found and fixed

1. **Disk guard.** The first launch aborted with
   `RuntimeError: Insufficient disk space: 2706100224 bytes free` (guard is
   5 GB). The WSL2 virtual disk held 21 GB with 17 GB of it in `~/.cache`
   (pip 3.0 GB, editor runtime caches, Whisper models). The pip cache was
   cleared, WSL was made sparse (`wsl --manage Ubuntu-24.04 --set-sparse true`)
   and the distro was shut down; free space rose to 12.84 GB. No project
   dataset, checkpoint or report was deleted.
2. **CUDA OOM at first step.** `--vram-fraction 0.35` capped allocation at
   4.18 GiB and the first forward pass asked for 16 MiB more. Relaunched at 0.7
   with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (the option is
   reported unsupported on this Windows build and had no effect). The run then
   completed at 6,144 MB reserved.
3. **The scheduler ignored `--learning-rate` on resume.** `LambdaLR` adopts
   `initial_lr` from the resumed optimizer state, so the requested 3.5e-4 was
   replaced by the checkpoint's 1.5e-4. Measured: 3.0309e-5 at step 4,020,
   exactly 1.5e-4 × 980/4,850. The trainer now resets `initial_lr` from
   `--learning-rate` before building the scheduler
   (`scripts/train_python_specialization.py`), so this run's LR was lower than
   configured and future runs will honour the flag.

## Results — frozen benchmark (39 tasks, greedy, penalty 1.1)

| Metric | c7 @1000 | c9 @2000 | c10 @4000 | c11 @5000 |
|---|---|---|---|---|
| Non-empty | 100% | 100% | 100% | 100% (39/39) |
| Substantive (>1 line) | 94.87% | 100% | 97.44% | 97.44% (38/39) |
| Python syntax valid | **94.87%** | 92.31% | 92.31% | **94.87%** (37/39) |
| Expected solution contained | 0.00% | 2.56% | 2.56% | 0.00% |
| Immediate EOS | 0.00% | 0.00% | 0.00% | 0.00% |
| Repetition-free tasks | 64.10% | not re-measured | 74.36% | **89.74%** (35/39) |
| Mean repeated-line rate | 6.77% | not re-measured | 4.86% | **2.82%** |
| Mean completion tokens | 46.49 | 45.51 | 49.54 | 44.0 |
| **Functional pass (sandbox)** | **10.26%** (4/39) | 7.69% (3/39) | 7.69% (3/39) | **5.13%** (2/39) |
| Failure stages | 30 test / 3 exec / 2 parse | 28 / 7 / 3 | 27 / 6 / 3 | 32 / 3 / 2 |

Cycle 11 passes `py-basic-002` and `py-algo-001`. It regains `py-basic-002`
(a cycle-7 pass) and loses `py-cond-002`, `py-nl-003` and `py-debug-002`, which
passed in cycles 9–10. Syntax ties the cycle-7 high; the repetition metrics are
the best measured.

The two parse failures are both in the exceptions category: `py-exc-001`
(unterminated string literal, line 9) and `py-exc-002` (unclosed parenthesis,
line 22). Both were semantic failures in cycle 10, so this is truncation, not a
new capability gap.

Undefined-name failures are 7 in cycle 11, versus 10 in cycle 9 and 4 in cycle
10: worse than the immediately preceding cycle, better than cycle 9.
`py-list-002` (`counts`), `py-cond-001` (`fizzbuzz`), `py-algo-002` (`two_sum`),
`py-file-001` (`read_lines`), `py-file-002` (`write_lines`),
`py-async-001` (`fetch_delay`) and `py-test-001` (`unittest` not imported). Six
of the seven are missing function names, not missing container names — the new
variable-adherence axis did not transfer to the benchmark.

## Results — visible held-out suite (302 tasks)

| Metric | c10 @4000 | c11 @5000 |
|---|---|---|
| Non-empty | 99.67% (301/302) | 99.67% (301/302) |
| Python syntax valid | 89.74% | **93.05%** (281/302) |
| Strict pass | 7/302 (2.32%) | **11/302 (3.64%)** |
| Name-agnostic pass | 10/302 (3.31%) | **13/302 (4.30%)** |
| Failure stages | 261 test / 31 parse / 2 exec / 1 timeout | 267 test / 21 parse / 3 exec |

Per dataset:

| Dataset | c10 strict | c11 strict | c10 syntax | c11 syntax | c10 tokens | c11 tokens |
|---|---|---|---:|---:|---:|---:|
| MBPP 511–600 (90) | 0/90 | 0/90 | 87.78% | **95.56%** | 49.5 | 48.5 |
| HumanEval (164) | 5/164 | **7/164** (4.27%) | 90.24% | **92.07%** | 50.2 | 41.2 |
| Authored (48) | 2/48 | **4/48** (8.33%) | 91.67% | 91.67% | 51.3 | 53.7 |
| MBPP name-agnostic | 3/90 | 2/90 | — | — | — | — |

New HumanEval passes: `HumanEval_29` and `_30`, added to the stable
`_23/28/31/35/53` set. New authored passes: `auth-v1-a31` and `auth-v1-e12`
(algorithms and engineering), added to `auth-v1-f19` and `auth-v1-d04`. MBPP
keeps `mbpp:562` and `mbpp:600` name-agnostically and loses `mbpp:587`.

Cycle 11 is therefore the best measured checkpoint on every HumanEval metric
(7/164 functional, 92.07% syntax, 41.2 mean tokens), on MBPP syntax (95.56%,
ties cycle 9), on the authored set (4/48), and on the visible suite overall
(11/302 strict, 13/302 name-agnostic). Parse failures fell from 31 to 21, which
matches the shorter answers (41.2 vs 50.2 HumanEval tokens).

## Interpretation

1. The adherence-data hypothesis produced the first cycle in which every
   independent held-out split improved at once: HumanEval 5 → 7 of 164, authored
   2 → 4 of 48, MBPP syntax 87.78% → 95.56%, overall suite 7 → 11 of 302 strict.
   The frozen benchmark moved the other way, 3 → 2 of 39, which is one task and
   inside the noise of a 39-task suite.
2. The frozen benchmark remains the primary gate and it did not improve. The
   benchmark's own failure profile (six missing function names, two truncations
   in the exceptions category, non-terminating recursion in `py-rec-001`) is the
   same behavioural residue cycles 9 and 10 identified.
3. Container-name adherence did not transfer. The instruction now states a
   container name in 300 pairs and the response uses it, yet the remaining
   benchmark name failures are all function names. Function-name copying remains
   the single largest instruction-adherence defect (6 of 7 NameErrors).
4. Repetition and formatting are now solved to the best level measured
   (89.74% repetition-free, 2.82% repeated-line rate, 0% immediate EOS), so they
   are not the binding constraint.
5. Instruction validation loss reached 0.981555, the lowest measured. It fell in
   the same run in which frozen-benchmark functional performance fell, which
   confirms again that this selection metric does not track functional ability.
6. One 1,000-step continuation with one validation point cannot separate a data
   effect from checkpoint noise. Cycle 11 is evidence, not proof.

## Decision

- The promotion gate (functional pass above 4/39 **without** instruction syntax
  below 94.87%) is **not met**: 2/39 functional, 94.87% syntax. No promotion to
  best-functional.
- Best overall checkpoint for the frozen benchmark remains cycle 7 IFT v8
  `checkpoint_best_step_00001000.pt` (`2690e5ab9b017cdd`): 4/39 functional at
  94.87% syntax.
- Cycle 11's checkpoint is retained as the best checkpoint for the larger
  held-out suite (HumanEval, authored, MBPP syntax) and is kept as experiment
  evidence, not promoted across the gate.
- Cycle 12 should attack function-name copying directly and stop selecting on
  instruction loss:
  1. function-name adherence pairs where the response's `def` name is the only
     scored variable, including case-sensitive variants (`fizzBuzz` vs
     `fizzbuzz`) and plural/singular pairs;
  2. import-completeness pairs verified by executing the response without any
     prelude imports;
  3. a copy-weighted objective on the first response line rather than
     unlearning-style negative records;
  4. checkpoint selection on a held-out functional subset (MBPP name-agnostic)
     instead of instruction validation loss;
  5. keep the scheduler-base fix so the configured LR is actually applied.
- Disk headroom after cycle 11 and the full evaluation set is 12.63 GB
  (5 GB guard). WSL's virtual disk is sparse; it grows while the sandbox runs
  and is released when the distro stops.

## Artifacts

- Corpus v10: `studio/workspace/datasets/nyxo-code-python-corpus-v10`
- Run: `studio/workspace/runs/phase7-python-cycle11-adherence-data-f7d86aa4a3bd`
- Benchmark: `docs/evaluation/phase7_python_benchmark_v10_cycle11_pen1p1.json`
- Functional: `docs/evaluation/phase7_python_benchmark_v10_cycle11_pen1p1_functional.json`
- Visible suite: `docs/evaluation/phase7_python_heldout_v1_cycle11_c11_visible.json`
- Training log: `studio/workspace/cycle11_train.log`
- Failed launch log (OOM): `studio/workspace/cycle11_launch1_oom.log`
