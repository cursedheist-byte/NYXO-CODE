# Corpus v2 held-out evaluation — checkpoint step 4905

**Date:** 2026-11-05  
**Evaluation version:** `corpus-v2-heldout-v1`  
**Checkpoint:** `studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt`  
**Checkpoint SHA-256:** `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a`  
**Dataset:** `nyxo-code-coding-corpus-v2` (`9510e2bbd569455f800192021b8b498e`)

## 1. Verdict

**No. NYXO-CODE cannot generate usable code yet.**

The checkpoint improved held-out language-modelling loss substantially, but it
produced **0/25 exact matches**, **0/25 first-line matches**, **0/12 parseable
substantive Python/JavaScript completions**, and **0/7 Python/JavaScript
generation or debugging probes**. Outputs are dominated by degenerate token
loops such as `mote mote`, `IContent IContent`, long runs of `.` or `0`, and
stray closing braces. Two synthetic probes returned empty completions.

Lower loss is real; it is not evidence of coding capability. The model has
learned in-domain token statistics, not instruction following or program
synthesis.

**No generated code was executed.** No isolated execution environment exists on
this host (Docker and Podman are not installed), so unit-test pass rate is
unmeasured and reported as `null`.

**The checkpoint was preserved.** It was only read for evaluation. No training,
fine-tuning, overwrite, promotion, or checkpoint creation took place. The
SHA-256 above still matches the `.sha256` sidecar written when the run finished.

## 2. What was evaluated

| Item | Value |
| --- | --- |
| Dataset | `nyxo-code-coding-corpus-v2`, frozen |
| Test split | 19,620 records / 3,092,870 tokens / 18 sources |
| Validation split | 19,620 records / 3,081,230 tokens / 18 sources |
| Train split | 156,960 records / 26,153,642 tokens / 24 sources |
| Split mode | Source-disjoint; zero sources appear in more than one split |
| Model | 4,935,680 parameters, 6 layers, 4 heads, hidden 256, context 256, vocab 512 |
| Tokenizer | Byte-Level BPE `0.1.0`, artifact `cbc8a2ed…fc31` |
| Decoding | Greedy, temperature 0.0, top-k unset, max 96 new tokens |
| Device | CUDA (`NVIDIA GeForce RTX 5070`) |
| Execution | None; parsing only |

### Task suite (25 tasks)

- **12 held-out code-completion tasks** sampled only from the frozen **test**
  split: 4 each for Python, JavaScript and TypeScript. The prompt is a real
  code prefix ending at a line boundary; the expected output is the next real
  code line. Tasks came from 10 distinct test-split repositories.
- **13 original synthetic probes** that are not in the corpus: 4 code
  generation (Python, JavaScript, TypeScript, CSV), 2 instruction understanding,
  2 code explanation, 3 debugging/correction, 2 multi-file consistency/order.
- Synthetic prompts were written for this evaluation; they are not training
  samples.

## 3. Method and independence

### 3.1 Loss

Loss uses the same pipeline as training: BOS/EOS tokenization, batch size 32,
teacher forcing, padding ignored by `ignore_index`, and the mean of the 614
per-batch cross-entropy values.

The reproduced validation loss is **2.981569**, versus **2.9819587** recorded by
the training run. The difference is **0.00039 (0.013%)**, consistent with
non-deterministic CUDA reductions; it is not a protocol change.

### 3.2 Leakage checks

- Every corpus task is drawn from a test-split sample.
- Source isolation was verified across all 60 repositories: **24 train, 18
  validation, 18 test; zero sources in multiple splits**.
- An exact SHA-256 scan of all task prompt+expected content against all 156,960
  train records found **zero overlaps**.
- No exhaustive near-duplicate pairwise scan was run over 156,960 records for
  every task; corpus tasks are test-split samples by construction, and the
  synthetic probes are original. This residual check is stated as a limitation.

### 3.3 Syntax validity

- **Python:** `ast.parse`, parse only.
- **JavaScript:** `node --check` on a temporary `.mjs` file, parse only.
- **TypeScript:** no TypeScript compiler is installed, so TypeScript syntax is
  reported as **unavailable**. A delimiter-balance heuristic is recorded as a
  weak, non-syntax verdict.
- Completion tasks are parsed as prompt+completion after removing shared
  indentation; synthetic generation/debugging tasks are parsed as completion
  only.
- Only non-empty completions are counted. A separate **substantive** threshold
  requires at least 20 non-whitespace characters, because short fragments such
  as `}` or `...` can parse without being meaningful code.

### 3.4 Execution

No sandbox is implemented on this host. `docker` and `podman` are absent.
Generated code was never run. `node --check` and `ast.parse` parse without
executing. Unit-test pass rate is therefore `null`, not zero.

## 4. Results

### 4.1 Test and validation loss

| Checkpoint | Params | Training steps | Validation loss | Test loss | Test perplexity |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2_4905 (new)** | 4,935,680 | 4,905 | **2.981569** | **2.685737** | **14.669** |
| 5M phase5b | 4,935,680 | 420 | 4.531770 | 4.225885 | 68.44 |
| 5M phase5a smoke | 4,935,680 | 6 | 5.771131 | 5.761273 | 317.60 |
| 495K phase3 | 495,104 | 36 | 5.991275 | 5.872405 | 354.56 |

Test loss is lower than validation loss for every checkpoint, including
per-category:

| Category | Validation loss | Test loss |
| --- | ---: | ---: |
| code_pretraining | 2.868644 | 2.653999 |
| documentation | 3.615404 | 2.903994 |
| software_engineering | 2.868539 | 2.253778 |
| testing_debugging | 2.754606 | 2.544115 |

The test split is genuinely easier for this model in every category. Possible
causes are repository composition and style at only 18 sources per split. No
leakage was found: source isolation and exact-content overlap checks are clean.
This is not evidence that the model generalises better than its validation loss
suggests.

### 4.2 Held-out task results

Harness outcome for the new checkpoint: **0/25 passed**, with 12
`incorrect_output`, 11 `expected_content_missing`, and 2 `empty_output`.

| Metric (new checkpoint) | Result |
| --- | ---: |
| Non-empty completions | 23/25 (92.0%) |
| Substantive completions (≥20 non-space chars) | 19/25 (76.0%) |
| Strict exact match | 0/25 (0%) |
| First-line match | 0/25 (0%) |
| Expected text contained | 0/25 (0%) |
| Python/JS syntax checked | 12 |
| Syntax valid | 0/12 (0%) |
| Substantive syntax valid | 0/12 (0%) |
| TypeScript syntax | unavailable (5 tasks, no compiler) |
| Unit-test pass rate | not measured (no sandbox) |

By task type (new checkpoint):

| Task type | Tasks | Non-empty | Substantive | Exact | Syntax checked/valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| code_completion | 12 | 12 | 10 | 0 | 8 / 0 |
| code_generation | 4 | 4 | 4 | 0 | 3 / 0 |
| debugging | 3 | 1 | 1 | 0 | 1 / 0 |
| code_explanation | 2 | 2 | 1 | 0 | n/a |
| instruction understanding | 2 | 2 | 2 | 0 | n/a |
| multi-file / repository | 2 | 2 | 1 | 0 | n/a |

By language (new checkpoint):

| Language | Tasks | Non-empty | Substantive | Syntax checked/valid |
| --- | ---: | ---: | ---: | ---: |
| Python | 8 | 8 | 8 | 7 / 0 |
| JavaScript | 7 | 6 | 5 | 5 / 0 |
| TypeScript | 6 | 5 | 3 | unavailable |
| Text (instruction/explanation/multi-file) | 4 | 4 | 3 | n/a |

### 4.3 Representative failures

The complete set of 25 outputs, prompts and expected values is in
`docs/evaluation/corpus-v2-heldout-v1_outputs.md` and
`docs/evaluation/corpus-v2-heldout-v1_outputs.json`.

Examples:

1. **Held-out Python completion** (`heldout-python-001`, expected
   `except Exception as error:`):

   ```text
   .________________________________________________________________________________________
   ```

2. **Held-out Python instruction-style completion** (`probe-generation-python-001`,
   expected `return`):

   ```text
    The The mote mote move move move mote mote mote mote mote mote mote mote mote mote mote mote mote mo
   ```

3. **Held-out JavaScript completion** (`heldout-javascript-006`, expected
   `const match = /\S/u.exec(line);`):

   ```javascript
   return undefined;

   return undefined;

   }
   ```

4. **Held-out TypeScript completion** (`heldout-typescript-011`, expected
   `return result;`):

   ```typescript
   }
   ```

5. **Code explanation probe** (expected discussion of an average):

   ```text
    {
         (!defined) {
                 session.default.toEqual(', 1);
                     if ('this model') {
   ```

6. **Multi-file consistency probe** (expected a cross-file risk):

   ```text
    {
   	return [];
   	}
   ```

### 4.4 Manual inspection

Manual inspection agrees with the automated scoring:

- The model often repeats a small set of tokens (`mote`, `move`, `IContent`,
  `model`, `session`, dots, zeros) until the 96-token limit.
- It sometimes emits plausible structural fragments such as `}`, `return`,
  `const`, or a type annotation, but not the requested construct.
- It never produced a complete function, a corrected line, an explanation, a
  requirement list, or a cross-file answer.
- Two synthetic debugging probes returned empty output.
- The two "syntax valid" cases for the 5M smoke checkpoint are trivial
  completions under 20 characters, which is why the substantive syntax rate for
  that checkpoint is 0/25. Syntax rate alone is misleading for very weak models.

## 5. Historical comparison

### 5.1 Identical `core_v1` fixture (10 tasks, 16 greedy tokens)

This reruns the exact historical fixture with the same runner and scoring rules
as `docs/EVALUATION_BASELINE_REPORT.md`.

| Checkpoint | Fixture loss | Perplexity | Exact | Prefix | Syntax |
| --- | ---: | ---: | ---: | ---: | ---: |
| **v2_4905 (new)** | **3.650830** | **38.51** | 0% | 0% | 22.22% (2/9) |
| 5M phase5b step 420 | 4.655018 | 105.11 | 0% | 20% | 11.11% (1/9) |
| 5M phase5a smoke step 6 | 5.539318 | 254.50 | 0% | 60%* | 100%** |
| 495K phase3 step 36 (available artifact) | 5.031272 | 153.13 | 0% | 40%* | 33.33% (3/9) |
| *Historical* 5M step 420 | 4.655018 | 105.11 | 0% | 20% | 11.11% |
| *Historical* 495K step 2 | 5.808015 | 332.96 | 0% | 100% | 66.67% |

\* Prefix match is inflated by empty completions: an empty completion is
trivially a prefix of any expected string.  
\** One hundred percent syntax "validity" here is also inflated by empty or
comment-only completions; the substantive syntax rate is zero.

The 5M step-420 checkpoint reproduces the historical `core_v1` values exactly,
which validates that the evaluation path is consistent. The available 495K
artifact is **step 36**, while the historical table records **step 2**; their
numbers are therefore not directly comparable, and the difference should not be
read as a regression or improvement of the same checkpoint.

The new checkpoint improves `core_v1` loss from 4.655 to 3.651 (−21.6%) but
still produces no exact match and only two accidental syntax-valid fragments.

### 5.2 Historical phase5b 8-task fixture (16 greedy tokens)

| Checkpoint | Passed | Failure categories |
| --- | ---: | --- |
| v2_4905 | 0/8 | 8 expected_content_missing |
| 5M step 420 | 0/8 | 8 expected_content_missing |
| 5M smoke step 6 | 0/8 | 4 empty_output, 4 expected_content_missing |
| 495K step 36 | 1/8 | 5 empty_output, 2 expected_content_missing |

The 5M smoke result reproduces the recorded phase5b baseline (0/8, same failure
split), so the harness remains compatible with the historical artifact.

### 5.3 Comparison on the new 25-task suite

The new checkpoint has the lowest test loss of the four checkpoints
(2.6857 vs 4.2259, 5.7613 and 5.8724) and the highest non-empty rate (92% vs
68%, 20%, 16%), but **every checkpoint has 0/25 exact matches and 0 substantive
syntax-valid outputs**. Loss and output length improved; capability did not.

## 6. Limitations

- **No execution.** Unit-test pass rate, runtime correctness, and security
  behaviour of generated code are unmeasured. No sandbox exists on this host.
- **TypeScript syntax is unmeasured.** No compiler is installed; the
  delimiter-balance heuristic is not a syntax verdict.
- **Fragment parsing.** Held-out prompts start mid-file; parsing
  prompt+completion as a standalone module can fail for contextual reasons even
  if a continuation would be valid inside the original file. This affects some
  syntax results but not the exact-match, empty-output, or degeneration
  findings, which are unambiguous.
- **Small task suite.** 25 tasks are representative probes, not a statistically
  powered coding benchmark. The corpus-completion subset is 12 tasks.
- **No exhaustive near-duplicate leakage scan.** Exact hashes and source
  isolation are clean; a full pairwise near-duplicate scan of 156,960 training
  records per task was not practical.
- **Single checkpoint per comparison.** The new model was evaluated at its final
  step only; intermediate checkpoints were not selected by evaluation loss.
- **Source composition.** Test loss is lower than validation loss in every
  category. With 18 sources per split, repository style is a plausible cause,
  but this evaluation cannot separate that from other effects.

## 7. What it does well, and what needs improvement

### What it does well

- **In-domain next-token prediction:** test loss fell to 2.686 (perplexity
  14.67), well below the 4.226 of the 5M step-420 checkpoint and 5.872 of the
  available 495K checkpoint.
- **Produces non-empty output:** 23/25 held-out prompts received a non-empty
  continuation, and 19/25 were at least 20 non-whitespace characters.
- **Learns shallow code texture:** occasional `return`, `const`, type
  annotations and closing braces appear in plausible positions, and two
  `core_v1` fragments parse.
- **Deterministic and reproducible:** the evaluation is greedy and the 5M
  historical metrics reproduced exactly.

### What needs improvement

1. **Instruction following and task formatting.** The model has only seen raw
   corpus continuation; it does not answer prompts, fix code, or explain code.
   Task-formatted instruction data and supervised fine-tuning are missing.
2. **Code synthesis.** It cannot complete a function or produce a correct line.
   More training tokens/steps and a substantially larger model are likely
   required, but neither guarantees capability.
3. **Tokenizer granularity.** Vocabulary 512 is extremely small for source code;
   the 8K/16K/24K/32K candidates already exist as research artifacts. A
   tokenizer decision remains an owner decision and was not made here.
4. **Context.** The 256-token limit prevents multi-file understanding and most
   real functions. Multi-file probes were answered with unrelated fragments.
5. **Decoding.** Greedy decoding exposes repetition loops. Repetition penalties,
   sampling controls, or constrained decoding may reduce degeneration, but they
   do not substitute for capability.
6. **Evaluation depth.** A sandboxed unit-test runner is needed to measure
   functional correctness. Docker/Podman are absent; implementing a safe,
   resource-limited sandbox is a separate, owner-approved task.
7. **Training duration.** One epoch over 26.15M tokens is a pilot, not a
   capability run. Further training requires explicit owner approval.

## 8. Artifacts

| Artifact | Path |
| --- | --- |
| Task definitions (25) | `docs/evaluation/corpus-v2-heldout-v1_tasks.jsonl` |
| Summary and leakage record | `docs/evaluation/corpus-v2-heldout-v1_summary.json` |
| New checkpoint full results | `docs/evaluation/corpus-v2-heldout-v1_v2_4905.json` |
| 5M step-420 results | `docs/evaluation/corpus-v2-heldout-v1_5m_420.json` |
| 5M smoke results | `docs/evaluation/corpus-v2-heldout-v1_5m_smoke.json` |
| 495K results | `docs/evaluation/corpus-v2-heldout-v1_495k.json` |
| Generated outputs (Markdown) | `docs/evaluation/corpus-v2-heldout-v1_outputs.md` |
| Generated outputs (JSON) | `docs/evaluation/corpus-v2-heldout-v1_outputs.json` |
| `core_v1` compatibility rerun | `docs/evaluation/legacy_core_v1_recheck.json` |
| phase5b fixture rerun | `docs/evaluation/phase5b_fixture_recheck.json` |
| Evaluation scripts | `scripts/evaluate_corpus_v2_heldout.py`, `scripts/evaluate_legacy_compatibility.py` |
| Training run telemetry | `studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/` |

## 9. Preservation statement

The evaluated checkpoint is unchanged:

- Path: `studio/workspace/runs/3e00f898b6fe4b3e9aa46aace844bb68/checkpoint_step_00004905.pt`
- Size: 59,336,795 bytes
- SHA-256: `767ee4b6cd2eb156da80bdda9de7517abe1cf0fd0d14c5c6b290a7320e84c89a`
- `.sha256` sidecar: matches
- Training steps run during this evaluation: **0**
- Fine-tuning: **none**
- Checkpoint promotion: **none**
- Existing datasets and earlier checkpoints: **preserved**
- Generated code executed: **none**
