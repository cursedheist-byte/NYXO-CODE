# Phase 7 failure audit — why NYXO-CODE cannot follow coding instructions

**Date:** 2026-11-05  
**Baseline:** checkpoint `checkpoint_step_00004905.pt` (run
`3e00f898b6fe4b3e9aa46aace844bb68`), 4,935,680 parameters  
**Evidence:** `docs/CORPUS_V2_HELDOUT_EVALUATION.md`,
`docs/evaluation/corpus-v2-heldout-v1_summary.json`,
`docs/PRODUCTION_TOKENIZER_COMPARISON.md`, `docs/TOKENIZER_SCALING_ANALYSIS.md`,
dataset `9510e2bbd569455f800192021b8b498e`

## 1. Observed failure

The checkpoint predicts in-domain next tokens reasonably well but does not
answer instructions:

| Measurement | Result |
| --- | ---: |
| Validation loss | 2.981569 (ppl 19.719) |
| Held-out test loss | 2.685737 (ppl 14.669) |
| Exact match | 0/25 |
| Substantive Python/JS syntax-valid | 0/12 |
| Harness passes | 0/25 |
| Non-empty output | 23/25 |
| Typical output | `mote mote`, `IContent IContent`, long dots, `return undefined;` |

This is not a small tuning miss. The training objective and the evaluation
objective are different tasks.

## 2. Root causes, with evidence

### C1 — No instruction-response training data (critical)

The corpus contains **no** instruction/response pairs. Content types are raw
source, tests, documentation and configuration:

| Content type | Records |
| --- | ---: |
| test | 78,281 |
| source | 60,195 |
| documentation | 49,783 |
| config / manifest / build | 7,941 |
| api_definition | 13 |

Every training sequence is a raw text chunk. The model never sees a prompt, a
response, a role boundary, or a stop condition. It therefore learns to continue
code, not to answer a request. `category E` (instruction/response) is empty.

**Impact:** highest. Even a perfect tokenizer and a larger model cannot learn
instruction following from continuation-only data.

### C2 — Tokenizer and context discard 91% of the corpus (critical)

Active tokenizer: byte-level BPE, vocabulary 512, 1.4128 characters/token.
Active context: 256 tokens.

- Median repository chunk needs **323 tokens** under the active tokenizer.
- Only **9.7%** of chunks fit 256 tokens.
- **2,121,993 of 2,331,339** extraction candidates were rejected for context;
  the final corpus is 32.3M tokens instead of roughly 259M.
- Vocabulary 8,192 raises fit to **98.6%**, median 137 tokens, 2.26×
  compression, for +1.97M parameters (6.90M total).
- Vocabulary 16,384 reaches 99.0% for 8.99M total parameters.

**Impact:** critical. The surviving chunks are short, arbitrary windows. This
also explains why the model sees little complete code and why multi-file
requests cannot fit.

### C3 — Training chunks are mid-block fragments, not complete units (high)

Of 60,195 `source` chunks:

- **67.9%** start with whitespace, i.e. in the middle of an indented block.
- Only **41.6%** contain a `def`, `class`, `function`, `const` or `export`
  declaration.
- Chunk token counts: median 177, p90 247, p99 256, max 256.

The model is trained on syntactically incomplete fragments. Its syntax rate is
therefore not surprising. A continuation may be locally plausible but invalid
as a standalone program.

**Impact:** high. Data should be segmented at function/class boundaries where
possible, not at fixed token windows.

### C4 — Prompt/BOS mismatch between training and generation (high, cheap fix)

Training encodes each sample with `add_special_tokens=True`, so every sequence
is `BOS … EOS` (`src/training/data/streaming.py`,
`src/tokenizer/tokenizer.py:47`).

Generation calls `tokenizer.encode(prompt)` with the default
`add_special_tokens=False` (`src/model/generation.py:79`). The model is asked to
continue a prompt that does not start with the BOS token it always saw during
training. The EOS token is also treated only as a stop symbol, never as a
trained response boundary.

**Impact:** high relative to its cost. It is a one-line experimental change and
must be tested before concluding that the model cannot follow format.

### C5 — Model capacity is very small (high)

4.94M parameters: 6 layers, 4 heads, hidden 256, FFN 1024, tied embeddings,
vocabulary 512. This is a technical pilot, not a coding-assistant capacity.
One epoch over 26.15M train tokens is also a pilot duration.

**Impact:** high for capability, but increasing size without fixing C1–C4 would
only produce a larger model that still cannot follow instructions.

### C6 — Training data is dominated by tests and raw text (medium)

- Tests are **39.9%** of all records.
- Source is 30.7%; documentation 25.4%.
- Languages: TypeScript 32.5%, Markdown 16.9%, JavaScript 16.9%, text 6.5%,
  Python 5.2%, Rust 4.3%.
- Category validation losses differ: code_pretraining 2.87, documentation 3.62,
  software_engineering 2.87, testing_debugging 2.75.

The mixture teaches test syntax and documentation prose more than it teaches
Python/JavaScript program synthesis. Instruction data must rebalance toward the
requested capabilities.

### C7 — Decoding has no anti-repetition control (medium)

`generate_ids` uses greedy argmax with no repetition penalty and stops only on
EOS (`src/model/generation.py:47`). The observed `mote mote` / `IContent
IContent` loops are the expected failure mode of greedy decoding on an
undertrained model. A repetition penalty and a stop-sequence check are cheap
experiments; they do not replace capability but they make outputs interpretable.

### C8 — The evaluation harness measures the wrong thing for capability (medium)

`run_evaluation` scores exact/contains on 16–96 generated tokens, checks Python
syntax with `ast.parse`, and has no JavaScript/TypeScript syntax checker and no
execution sandbox. `unit_test_pass_rate` is `null`. This is honest, but it
cannot distinguish "wrong code" from "code that would run".

**Impact:** medium now; high before any functional claim. A sandbox remains
unavailable (Docker/Podman absent), so functional pass rate must stay `null`.

### C9 — No checkpoint selection by capability (medium)

The run selected the final step. There is no best-validation, best-syntax or
best-functional checkpoint registry, and no promotion rule beyond "do not
promote without evidence".

### C10 — No task formatting or role tokens in the tokenizer (medium)

The 512-token vocabulary has only generic special tokens (`<pad>`, `<bos>`,
`<eos>`, `<unk>`, etc.). There are no instruction/response or language tags.
Plain-text delimiters (`### Instruction:`, `### Response:`) can be used without
changing the tokenizer, which is the fastest path for Cycle 1. Dedicated role
tokens are a later tokenizer decision.

## 3. Prioritised improvement plan

| Priority | Change | Why | Cost |
| --- | --- | --- | --- |
| P0 | Build instruction-response data with explicit format | C1, C10 | medium |
| P0 | Fine-tune from the baseline with that data, same tokenizer/architecture | validates C1 cheaply | ~30 min |
| P0 | Add BOS-aware prompt encoding and repetition penalty | C4, C7 | low |
| P1 | Build an 8K tokenizer artifact and a compatible new model, retrain on recovered longer chunks | C2, C3 | high |
| P1 | Re-segment data at function/class boundaries | C3 | high |
| P1 | Rebalance data away from 40% tests | C6 | medium |
| P2 | Increase context and/or capacity with measured memory | C5 | high |
| P2 | Sandboxed functional evaluation | C8 | high, owner decision |

## 4. Cycle 1 decision

Cycle 1 tests the cheapest high-impact hypothesis: **if the model is given
explicit instruction→response examples and BOS-aligned generation, does it
begin to follow the format and produce non-degenerate answers?**

Constraints:

- Same tokenizer artifact and same model configuration. No checkpoint
  incompatibility.
- Fine-tune **from** the preserved baseline; write to a new run directory;
  never overwrite the baseline.
- Instruction data is synthetic and separately labelled. Responses derived from
  real docstrings/comments are marked as source-derived; injected bug fixes are
  marked synthetic.
- Training data comes only from the frozen **train** split. Held-out tasks are
  never used for training.
- Bounded steps, recoverable checkpoints, resource checks before launch.
- No generated code is executed.

If Cycle 1 fails to improve instruction following, Cycle 2 moves to the 8K
tokenizer + re-segmented corpus + new model, because C2/C3 then become the
dominant blockers.

## 5. What this audit does not claim

- It does not claim the baseline is useless: its loss is genuinely lower.
- It does not claim instruction data alone will produce a coding assistant.
- It does not claim lower loss equals capability.
- It does not authorise a tokenizer replacement, checkpoint promotion, or
  execution of generated code.
