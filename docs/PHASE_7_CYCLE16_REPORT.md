# Phase 7 — Cycle 16 Report (further token budget + continuation-shifted mixture)

Date: 2026-11-15
Model: 29,676,544-parameter decoder-only (8L/8H/hidden 512/FFN 2,048/ctx 512, tied embeddings)
Tokenizer: `phase7-8k-v1` (vocab 8,192, BOS 2, EOS 3, PAD 0)
Dataset: `nyxo-code-python-corpus-v11`, id `fafc3c9a670d962f605c6bb9ad5b4674`
Reference best: cycle 15 (`0fa9f6fb…`, SFT step 3,000, val 1.258183)

## Objective

Cycle 16 tested two changes at once, on cycle-15 evidence:

1. 15,000 further pretraining steps at a lower LR (1.2e-4) from the cycle-15
   pretrain best, to see whether the validation curve still descends.
2. An SFT mixture shifted toward continuation and verified task pairs
   (instruction 0.50, continuation 0.25, task 0.20) to target the semantic and
   name-resolution failures seen on the frozen benchmark.

## Training

### Pretraining

| Field | Value |
| --- | --- |
| Run (first segment) | `phase7-python-cycle16-29m-pretrain-ext-3789b7860937` |
| Run (resumed segment) | `phase7-python-cycle16-29m-pretrain-auto-20261115112418-e5413ef86447` |
| Steps | 15,000 |
| LR | 1.2e-4 after 300-step warmup |
| Validation | 1,250 → 1.322305, 2,500 → 1.328056, 3,750 → 1.334164 (first segment, loss rising) |
| Resumed validation | 3,750 → 1.294302, 5,000 → 1.282596, 6,250 → 1.281951, 7,500 → 1.280360, 8,750 → 1.271474, 10,000 → 1.268526, 11,250 → 1.264276, 12,500 → 1.263766, 13,750 → 1.261012, 15,000 → **1.259810** |
| Best checkpoint SHA-256 | `911bb89f441e52b373b8422324332f21917675a53db5bfb59f57efe78c71d1b6` |

The first segment is not directly comparable to the resumed segment: the resumed
run reloaded optimizer state from its own latest checkpoint after the trainer
process exited, and its schedule restarted at step 0 → 15,000 with a fresh warmup.
Net effect: 15,000 extra steps moved validation from 1.258258 (cycle 15, step
30,000) to 1.259810 — the further-pretraining curve has flattened, and the
additional segment did not beat cycle 15.

### SFT

| Field | Value |
| --- | --- |
| Run | `phase7-python-cycle16-29m-sft-v11-20261115122045-4fd3fc48b57f` |
| Init | cycle-16 pretrain best step 15,000 (weights only) |
| Steps | 3,000 |
| LR / warmup | 2.5e-4 / 150 |
| Mixture | instruction 0.50, continuation 0.25, task 0.20 |
| Validation | 250 → 1.326517, 500 → 1.337311, 750 → 1.329042, 1,000 → 1.325452, 1,250 → 1.317562, 1,500 → 1.309673, 1,750 → 1.306426, 2,000 → 1.295878, 2,250 → 1.291589, 2,500 → 1.284699, 2,750 → 1.278260, 3,000 → **1.274637** (instruction val 0.912449) |
| Probes | non-empty 1.0, immediate EOS 0.0, mean 60.12 tokens |
| Elapsed | 1,149.75 s |
| Best checkpoint SHA-256 | `35dfffd1fbb6404b426021b0efade634a100472c56b379ac8301e34917c5a9f6` |

## Functional evaluation (WSL2 sandbox, greedy, repetition penalty 1.1)

### Frozen 39-task benchmark

| Metric | Cycle 15 | Cycle 16 |
| --- | --- | --- |
| Non-empty | 39 / 39 | 39 / 39 |
| Syntax | 37 / 39 (94.87%) | 37 / 39 (94.87%) |
| Contained-name | 1 / 39 | 1 / 39 |
| Immediate EOS | 0 / 39 | 0 / 39 |
| Mean output | 49.49 tokens | 52.38 tokens |
| **Functional pass** | **5 / 39 (12.82%)** | **3 / 39 (7.69%)** |
| Failure stages | test 29, exec 3, parse 2 | test 29, exec 5, parse 2 |

Passed (cycle 16): `py-basic-001`, `py-list-003`, `py-algo-001`.
Lost relative to cycle 15: `py-nl-001` (now exec-stage `NameError`), `py-rec-001`
(now parse-stage syntax error). Gained: none.

### 302-task held-out development split (visible only)

| Subset | Cycle 15 | Cycle 16 |
| --- | --- | --- |
| Authored | 6 / 48 | 3 / 48 |
| HumanEval | 6 / 164 | 4 / 164 |
| MBPP | 1 / 90 | 2 / 90 |
| **Overall** | **13 / 302 (4.30%)** | **9 / 302 (2.98%)** |
| Name-agnostic | 14 / 302 (4.64%) | 9 / 302 (2.98%) |
| Alias-bound | 1 / 67 | 0 / 70 |
| Syntax | 89.74% | 90.07% |

Output: `docs/evaluation/phase7_python_heldout_v1_cycle16_pen1p1.json`.

## Capability read-out

- 29 of 34 failures reach the test stage in both cycles: the model writes code
  that parses, imports and runs, but the logic is wrong. This is a semantics
  ceiling, not a formatting one.
- Representative failures: `py-arith-001` (median) returns the lower middle
  element instead of averaging the two middle values; `py-cond-001` emits a bare
  `for` loop with no function; `py-oop-001` defines `class Bank(self, amount)`
  instead of the required `BankAccount(...)`; `py-nl-002` drifts into
  word-frequency counting instead of returning the longest words.
- Name adherence is still the largest structural gap: 1/39 contained names,
  0/67 MBPP alias recovery elsewhere.
- The continuation-shifted mixture increased execution-stage failures (3 → 5)
  and lost two previously passing tasks, so the mixture change did not help the
  instruction-templated benchmark.

## Decision

Cycle 16 is not promoted: benchmark 5 → 3 of 39 and held-out 13 → 9 of 302, with
the authored subset falling 6/48 → 3/48. Cycle 15's SFT best (`0fa9f6fb…`)
remains the best overall checkpoint on every functional measure. Two conclusions:

1. The token-budget lever has flattened at this corpus size (~1.6B cumulative
   pretraining tokens on 28.7M tokens/epoch); another blind pretraining segment
   is not justified by this result.
2. Raising continuation share at the expense of instruction share hurts the
   instruction-templated benchmark. Cycle 17 therefore returns to the cycle-15
   mixture (instruction 0.55, continuation 0.15, task 0.20) and extends the SFT
   curve that was still descending at step 3,000, to 4,500 steps from the
   cycle-15 pretrain best.
