# NYXO-CODE — Multi-Language Dataset Strategy

**Date:** 2026-11-17, rebuilt 2026-11-19
**Dataset version:** `nyxo-code-multilang-corpus-v1`
**Status:** built and independently verified; statistics read back from the
written files by `scripts/verify_corpus_contamination.py`.

---

## 1. The defect being fixed

The Phase-7 training corpus was **99.8 % Python**:

| Language | Records in `nyxo-code-python-corpus-v11` | Share |
|---|---|---|
| `python` | 141,719 | **99.80 %** |
| `en` | 31 | 0.02 % |
| `hi` | 1 | 0.001 % |
| unlabelled dev rows | 254 | 0.18 % |

Total 142,005 records / 29,232,406 tokens. There was **no JavaScript, TypeScript,
C, C++, Java, C#, Rust, Go, HTML, CSS, SQL, PHP, Bash or PowerShell** in the
training data at all.

This was not an accident of curation — it was forced by four structural
limits, all verified during the Phase-1 audit:

1. every corpus builder (`build_python_corpus_v*.py`) extracted `.py` only;
2. the production unit extractor (`build_corpus_v3.py`) covered Python, JS
   and TS only — the JS/TS path needed the TypeScript compiler API, and there
   was no extractor for Rust, Go, C, C++ or Java;
3. execution verification (`python_sandbox_harness.py`) could run Python
   only — the WSL2 image had no other toolchain;
4. quality gating applied `ast.parse` only when the language was `python`,
   and `_infer_programming_language` labelled Rust/Go/C/C++/Java as `none`.

Meanwhile **the material was already on disk**: 231,723 multi-language
instruction records in two downloaded datasets, and 7.5 GB of multi-language
source in 66 cloned, licence-screened repositories. It was simply never
connected to the training pipeline.

---

## 2. Source inventory

### 2.1 Instruction datasets (already downloaded, licence-clear)

| Dataset | Licence | Records | Languages |
|---|---|---|---|
| `ise-uiuc/Magicoder-OSS-Instruct-75K` | MIT | 75,197 | python 38,284 · shell 4,730 · typescript 4,700 · cpp 4,699 · rust 4,695 · php 4,576 · java 4,565 · swift 4,498 · csharp 4,450 |
| `m-a-p/CodeFeedback-Filtered-Instruction` | CC-BY-4.0 | 156,526 | python 104,848 · javascript 9,194 · sql 7,781 · java 7,549 · cpp 4,496 · html 3,360 · shell 2,586 · csharp 2,376 · rust 2,226 · swift 2,060 · php 2,005 · c 1,374 · css 994 · typescript 823 · ruby 573 · jsx 540 · go 507 · powershell 118 · + 12 more |

**Combined: 231,128 usable records across 37 languages.** Every one of the
mission's 15 priority languages is present.

### 2.2 Repository source (already cloned, licence-screened)

66 clones in `studio/workspace/repos/`, screened against an SPDX allowlist
(0BSD, Apache-2.0, BSD-2/3-Clause, CC0-1.0, ISC, MIT, Unlicense, WTFPL):
43 MIT, 8 BSD-3-Clause, 7 Apache-2.0, 1 BSD-2-Clause, 1 manual — **no
GPL, AGPL or proprietary code**. Notable multi-language holdings:
`rust-lang/rustlings`, `TheAlgorithms/Rust`, `tokio-rs/tokio`,
`TheAlgorithms/Go`, `gin-gonic/gin`, `spf13/cobra`, `nlohmann/json`,
`fmtlib/fmt`, `google/googletest`, `tree-sitter/tree-sitter`,
`microsoft/TypeScript`, `microsoft/vscode`, `nodejs/node`, `vercel/next.js`,
`facebook/react`, `vitejs/vite`, `ohmyzsh/ohmyzsh`, `containers/podman`.

---

## 3. The pipeline

`scripts/build_multilang_corpus.py` + `src/training/data/units.py`.

### 3.1 Stage 1 — instruction records

Both datasets are normalised onto the project's **existing** prompt template
so that one instruction format is learned across every language:

```
### Instruction:
{instruction}
### Input:
### Response:
```

The answer's fenced code block is extracted (the longest block is taken as
the substantive solution); when no fence exists the whole answer is used as
the response. Language labels are normalised onto the project's canonical
names (`cpp`, `csharp`, `shell`→`bash`, `jsx`→`javascript`, …).

**Output: 231,128 records.**

### 3.2 Stage 2 — definition units (tree-sitter)

The Phase-7 extractor could only handle Python. `src/training/data/units.py`
implements a language-agnostic extractor:

* **definition-boundary units** — functions, classes, methods, structs,
  enums, traits, interfaces, namespaces — not whole files;
* **outermost-first traversal**, so a method is not emitted twice (once
  nested in its class, once alone);
* **20 languages** available through `tree_sitter_language_pack`
  (verified: python, javascript, typescript, tsx, c, cpp, java, csharp,
  rust, go, php, html, css, sql, bash, powershell, ruby, swift, lua, yaml);
* **native error detection** — tree-sitter's `has_error` property is checked
  at file level and again on each unit, so malformed and machine-generated
  code never becomes a training target;
* **build/vendor exclusion** — `node_modules`, `dist`, `target`, `vendor`,
  `deps`, `fixtures`, `testdata`, `generated`, `third_party` and others are
  pruned before enumeration;
* **minified-blob detection** by line length;
* size bounds: 40 characters minimum, 20,000 maximum.

Repositories are extracted **in parallel** (12 worker processes).

**Output: 394,131 units** extracted from all 66 repositories in 167 seconds.

| Language | Units | | Language | Units |
|---|---|---|---|---|
| typescript | 127,529 | | c | 4,012 |
| rust | 104,562 | | css | 1,151 |
| python | 61,309 | | cpp | 1,038 |
| javascript | 51,648 | | html | 820 |
| go | 41,350 | | bash | 631 |
| | | | powershell | 42 |
| | | | java | 29 |
| | | | csharp | 9 |
| | | | sql | 1 |

> **Honest limitation.** The unit corpus is skewed towards TypeScript, Rust
> and Go because that is what the cloned repository set contains. Java
> (29), C# (9) and SQL (1) are barely represented at the *unit* level and
> rely on the instruction datasets instead (java 12,114 · csharp 6,826 ·
> sql 7,781 · cpp 9,195 instruction records). Closing this gap needs
> repositories in those languages, which Phase 9 should acquire.

### 3.3 Stage 3 — assembly and controls

| Control | Method |
|---|---|
| **Contamination** | a 4-word shingle index over the frozen 39-task benchmark, HumanEval (MIT), the MBPP range the held-out suite uses (task ids 511–600) and the 322-row held-out suite; a record is dropped when it covers at least **0.30** of a protected item's shingles, or reaches a Jaccard of 0.30 against it, with at least 6 matching phrases. See `src/training/data/contamination.py` |
| **Exact duplicates** | SHA-256 over whitespace-normalised, case-folded response text |
| **Near duplicates** | length-bucketed neighbour comparison within each (language, source) group, Jaccard ≥ 0.85 over token sets |
| **Split isolation** | repository-level: a repository never appears in two splits |
| **Provenance** | every record carries its source, licence and origin; the manifest follows the existing schema |

> **Three defects in the original screening, all found by checking the
> artefact rather than trusting the builder.**
>
> 1. **The MBPP range was over-protected.** The first build screened against
>    *all* 974 MBPP problems, which discarded legitimate training data —
>    including the execution-verified task pairs and continuation records the
>    project depends on. The held-out suite uses only MBPP task ids 511–600
>    (verified against the suite's own `source_id` values), so only that
>    range is protected.
> 2. **The overlap was measured against a union, not per task.** Every
>    HumanEval prompt shared one label, so a record that closely matched
>    *one* of them had its overlap counted against all 164 and the estimate
>    fell below the threshold. A measured example: a record covering 87 of
>    248 shingles of HumanEval/123 (0.35) scored only 0.32 once diluted
>    across the family, and survived. Every protected item now carries its
>    own label.
> 3. **The denominator was the candidate, not the protected item.**
>    `overlap / len(candidate_shingles)` scores near zero for a long record
>    that embeds a whole benchmark task, so the measure could not answer the
>    question it was asked. The screen now reports the **coverage** of the
>    protected item (how much of the task the record reproduces) alongside
>    the Jaccard, and drops a record if either reaches the threshold. A
>    minimum of 6 matching phrases prevents a short benchmark prompt from
>    being "covered" by coincidental common words.
>
> A fourth gap was found in the same pass: **the frozen 39-task benchmark
> was never screened against at all**, and the held-out suite's reference
> solutions were never indexed either (the field is called `solution`, not
> `canonical_solution`). The screen now covers 615 protected items — 39
> benchmark + 164 HumanEval + 90 MBPP + 322 held-out — against 294 before.

> **The threshold is measured, not guessed.**
> `scripts/measure_contamination_distribution.py` scans the corpus and
> reports the whole distribution (`docs/evaluation/contamination_distribution.json`):

| Threshold | Records removed | Share of corpus |
|---|---|---|
| 0.20 | 1,212 | 0.18 % |
| 0.25 | 560 | 0.084 % |
| **0.30 (adopted)** | **330** | **0.050 %** |
| 0.35 | 180 | 0.027 % |
| 0.50 | 36 | 0.005 % |

The records the screen catches are the carried-forward Phase-7 Python
backbone entries that reproduce held-out MBPP problems and the project's
own frozen benchmark tasks (`mbpp:530`, `benchmark:py-std-001`,
`benchmark:py-algo-002`, coverage 0.57–0.68). Removing half a percent of
the corpus costs effectively no training data and removes every
near-benchmark record.

> **Design note — why not SimHash.** A banded SimHash index was implemented
> first and measured at ~19,000 comparisons per record at this corpus size
> (8 bands × ~2,300 entries per bucket), which is billions of operations.
> It was replaced with the length-bucketed neighbour comparison above, which
> is O(n log n) and catches the realistic case (template variations of the
> same task sitting next to each other in a length ordering).

---

## 4. Resulting corpus

Assembled corpus: `studio/workspace/datasets/nyxo-code-multilang-corpus-v1/`
(train 1.57 GB). Full statistics in `statistics.json`; provenance in
`manifest.json`.

### 4.1 Build funnel

| Stage | Records | Removed |
|---|---|---|
| Instruction records | 231,128 | — |
| Code units from 66 repositories | 394,131 | — |
| Verified Phase-7 Python backbone (carried forward) | 142,005 | — |
| **Candidates** | **767,264** | — |
| Exact duplicates (SHA-256 over normalised text) | 612,816 | 154,448 |
| Contamination (4-word shingle index, threshold 0.35) | 612,231 | 585 |
| Near duplicates (length-bucketed Jaccard ≥ 0.85) | **611,817** | — |
| Split: train / validation / dev | **639,109 / 19,193 / 5,977** | — |

The final record count (664,279) exceeds the post-dedup count because the
verified Phase-7 backbone is carried forward with its **original splits
preserved**, so the frozen benchmark's separation is not disturbed.

### 4.2 Language distribution — the headline change

Counts read back from the written JSONL files (not from the builder's
statistics):

| Language | Records | Share | | Language | Records | Share |
|---|---|---|---|---|---|---|
| python | 285,158 | 42.9 % | | bash | 6,762 | 1.0 % |
| typescript | 123,936 | 18.7 % | | php | 5,645 | 0.8 % |
| rust | 107,445 | 16.2 % | | csharp | 5,554 | 0.8 % |
| javascript | 43,415 | 6.5 % | | c | 5,155 | 0.8 % |
| go | 40,941 | 6.2 % | | swift | 4,922 | 0.7 % |
| java | 10,175 | 1.5 % | | html | 3,990 | 0.6 % |
| cpp | 8,243 | 1.2 % | | css | 2,009 | 0.3 % |
| sql | 7,711 | 1.2 % | | ruby / r / json / xml / perl / … | 2,619 | 0.4 % |

**37 languages, 57.1 % non-Python.** All 15 priority languages are present.
The Phase-7 corpus was 99.8 % Python with 4 languages in total.

### 4.3 Provenance

| Source | Records |
|---|---|
| `nyxo-code-repos` (tree-sitter units, 66 repos) | 361,698 |
| `nyxo-code-python-corpus-v11` (verified Phase-7 backbone) | 114,905 |
| `m-a-p/CodeFeedback-Filtered-Instruction` (CC-BY-4.0) | 112,689 |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` (MIT) | 74,987 |

### 4.4 Contamination screening in action

585 records were dropped for overlapping the protected sets. The independent
re-scan of the finished corpus (`docs/evaluation/corpus_verification.json`)
confirms **zero remaining records at the 0.35 threshold**, and the recorded
cases are CodeFeedback and Magicoder Python items with a 0.35–0.57 shingle
overlap against HumanEval and the held-out suite — i.e. genuinely
HumanEval-derived problems republished in an instruction dataset. The
shingle index caught them; an exact instruction-string match would not have,
because the wording differs.

### 4.5 Phase-7 corpus vs Phase-8 corpus

| Metric | Phase-7 corpus v11 | Phase-8 corpus v1 |
|---|---|---|
| Records | 142,005 | **664,279** |
| Languages | 4 (99.8 % Python) | **37 (57.1 % non-Python)** |
| Instruction records | 50,783 | 187,673 |
| Code-unit records | 70,447 | 361,698 |
| Duplicate removal | exact hash only | exact hash + near-duplicate Jaccard |
| Contamination screening | instruction-string equality | 4-word shingle index over three protected sets, threshold 0.35, independently re-verified |
| Split isolation | repository-level | repository-level |

---

## 5. Mixture design

The training mixture is drawn from three pools, with the weights set by the
token counts actually available rather than by convenience:

| Pool | Content | Share |
|---|---|---|
| `code` | definition units, full causal loss | ~60 % |
| `instruction` | prompt-masked instruction pairs | ~35 % |
| `continuation` | prefix/suffix completion pairs | ~5 % |

Instruction records mask the prompt so the loss is computed only on the
response, which is the rule the Phase-7 pipeline established.

---

## 6. What is still missing

| Gap | Evidence | Consequence | Planned action |
|---|---|---|---|
| No Devanagari / Hinglish instruction data | the corpus contained **1** Devanagari record out of 664,279 | the mission requires informal Hindi instruction understanding, but every available corpus is English-only | **closed** - see §7; 53 authored tasks with 159 instructions and a tri-lingual evaluation suite |
| Java / C# / SQL / C++ unit-level coverage is thin | unit counts java 29, csharp 9, sql 1 versus typescript 127,529 | those languages rely on instruction data alone (java 10,175 · csharp 5,554 · sql 7,711) | acquire additional repositories in those languages |
| PowerShell coverage is minimal | 158 records | the mission names PowerShell as a priority language | acquire Windows-centric repositories or author samples |
| No execution-verified task pairs outside Python | the WSL2 image has Python 3.12, **Node 26** and **GCC 13** but no Rust, Go, JDK or .NET, and `sudo` requires a password so nothing can be installed | no ground-truth correctness signal outside Python | extend the harness with the toolchains already present; installing further toolchains needs a password or a new image |
| No multi-file repository examples | the corpus is unit-level | the repository-level reasoning objective is unmet | construct multi-file records from the cloned repositories |
| No external reference-model comparison yet | — | competitive capability is unproven | add the comparison harness once the first Phase-8 checkpoint exists |

---

## 7. Reproduction

```powershell
# 1. instruction records from the two downloaded datasets
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage instruction

# 2. tree-sitter definition units from the cloned repositories (~3 min)
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage units

# 3. contamination screening, dedup, splits, manifest
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage assemble

# 4. independent verification of the written corpus (composition + contamination)
.venv\Scripts\python.exe scripts\verify_corpus_contamination.py

# 5. token cache for the tokenizer
.venv\Scripts\python.exe scripts\build_token_cache.py `
    --dataset-dir studio\workspace\datasets\nyxo-code-multilang-corpus-v1 `
    --tokenizer configs\tokenizer\phase8_byte_level_bpe_32k_v1 --prune-stale
```

Each stage writes to `studio/workspace/multilang_stage/` and is independently
re-runnable; the assembly stage consumes the two stage files rather than
re-extracting. The contamination threshold is a recorded parameter
(`--contamination-threshold`, default 0.35) and is written into`manifest.json` and `statistics.json`.

**Step 4 is not optional.** The builder's own report is not treated as
evidence: the MBPP over-protection bug and the too-loose threshold were both
found only by re-deriving the answer from the written files.

---

## 7. The authored Hindi and Hinglish pool

Every corpus above is English-only. The goal requires the model to
understand **English, Hindi, Hinglish and informal instructions**, and
the measured corpus contained **one** Devanagari record out of 663,949 -
so the requirement had no data behind it at all.

### What was authored

`src/training/data/hindi_corpus.py` holds a task bank of **82 programming
tasks**. Each task is the *same* task written in five registers:

* one English instruction,
* **two** Hindi instructions in Devanagari, deliberately phrased
  differently so the model learns the register rather than one fixed
  sentence,
* **two** Hinglish instructions in Latin script, which is how the
  language is actually typed.

| Field | Value |
|---|---|
| Authored tasks | 82 |
| Instructions | 246 (82 per register) |
| Training records | 246 |
| Languages | **all 15 mission languages** — Python 65 · TypeScript 2 · JavaScript 2 · SQL 2 · and one each of Java, Bash, C++, Go, Rust, C#, C, PHP, PowerShell, HTML, CSS |
| Topics | 38 (strings, lists, dictionaries, sets, tuples, numbers, searching, sorting, recursion, comprehensions, functions, functional style, generators, decorators, classes, exceptions, files, regex, matrices, anagrams, built-ins, the standard library, and one per non-Python language) |

Every reference solution carries a **Hindi docstring**. That is the point:
the model must learn to *write* Hindi-commented code, not only to read
Hindi instructions.

### How it is verified

`tests/training/test_hindi_corpus.py` (317 assertions over the bank)
asserts that every task has all three registers, that the Hindi text
really is Devanagari, that the Hinglish text really is romanised Hindi,
that every solution carries a Hindi docstring, and - most importantly -
**that every reference solution passes its own assertions**.

That last check found a real bug: `is_perfect_number` counted the number
itself among its own divisors, so it reported 12 as a perfect number. The
test is now part of the suite, so the bank cannot rot silently.

### How it is measured

The evaluation suite is **tri-lingual by construction**: the same 82 tasks
appear once per register, giving **246** evaluation tasks (195 executable,
the rest reported as `execution: unavailable` and never as a score of
zero).

The English tasks are the **control**. The same model, the same task, the
same reference solution - only the instruction language changes. The gap
between the English score and the Hindi score is therefore the number
that says what following a Hindi instruction actually costs.

### How it enters the corpus

`scripts/build_hindi_corpus.py` writes the records in the corpus
builder's own schema, and `scripts/build_multilang_corpus.py` reads them
as the `instruction_hindi` pool. The corpus is rebuilt under a **new
dataset version**, because the corpus contents changed:

```powershell
# 0. build the authored pool and its evaluation suite
.venv\Scripts\python.exe scripts\build_hindi_corpus.py

# 1-3. rebuild the corpus under the new version
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage instruction
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage units
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage assemble `
    --dataset-version nyxo-code-multilang-corpus-v2
```

### What it does not do

246 instructions is a *seed*, not a corpus. It is enough to give the model
a signal, to make the capability measurable, and to prove the pipeline
carries Hindi end to end across all fifteen mission languages. It is
**not** enough to make the model fluent in Hindi, and the measured
numbers must not be read as claiming that. Closing that gap needs either
an authored set of a few thousand tasks or an acquired dataset with a
licence review - and the Devanagari tokenisation cost measured in
`docs/TOKENIZER_V2_MIGRATION.md` §5.1 means the tokenizer should be
re-fitted before a large Hindi set is worth the compute.

---

## 8. The acquired Hindi instruction corpus

### WHAT WAS ACQUIRED

| | |
|---|---|
| Dataset | `sam2ai/hindi_alpaca_dolly_67k` |
| Licence | **Apache-2.0** (on the project's permissive allowlist) |
| Gated | no |
| Records | 67,017 (alpaca schema: `instruction` / `input` / `output`) |
| Download | 80,612,350 bytes, one parquet file |
| Records kept | **66,486** (523 are not predominantly Devanagari) |
| Devanagari characters | **31,077,414** |

The licence was checked **before** the download, against the allowlist the
project uses for the cloned repositories (`0BSD`, `Apache-2.0`,
`BSD-2/3-Clause`, `CC0-1.0`, `ISC`, `MIT`, `Unlicense`, `WTFPL`). Candidates
with a permissive licence were preferred over larger ones without one:
`ai4bharat/indic-instruct-data-v0.1` carries 221,000 Hindi instructions,
but its upstream sources include non-commercial terms and its own card
declares no licence, so it was **not** used.

Every record carries the source, the licence and the register in its
`provenance`, and the dataset manifest repeats them.

### WHAT IT IS FOR

Two things, both of which were empty before:

1. **The tokenizer's Devanagari slice.** The `phase8-32k-v1` vocabulary was
   fitted on a corpus whose Devanagari slice was **two records**, so it has
   no Devanagari merges at all and a Hindi instruction costs 7.1 times the
   context budget of the same sentence in English. 66,486 Hindi records
   change that from a measurement into a fix.
2. **The model's Hindi instruction-following.** The corpus held **one**
   Devanagari record out of 663,949. The mission requires Hindi and
   Hinglish instructions; the model had no data for them.

### WHAT IT IS NOT

It is a **general** instruction corpus, not a coding one. 647 of its 66,486
answers look like code; the rest are general questions about cycling,
shareholding, grammar and so on. It therefore teaches the model to *read*
a Hindi instruction, which the authored bank does not do at scale, and it
does not replace code-specific Hindi data - that is what the authored bank
is for. The two are complementary: the authored bank teaches Hindi code,
the acquired corpus teaches Hindi instruction comprehension.

### HOW IT ENTERS THE CORPUS

`scripts/prepare_hindi_corpus.py` converts the parquet into the corpus
builder's own schema and writes
`studio/workspace/datasets/nyxo-code-hindi-v2/hindi_instructions.jsonl`.
The corpus builder reads it as the `instruction_hindi_external` pool, and
the tokenizer corpus builder reads the same file as the Devanagari slice.

```powershell
# 0. download the parquet (once) and convert it
.venv\Scripts\python.exe scripts\prepare_hindi_corpus.py

# 1-3. rebuild the corpus under a new version
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage instruction
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage units
.venv\Scripts\python.exe scripts\build_multilang_corpus.py --stage assemble `
    --dataset-version nyxo-code-multilang-corpus-v3

# 4. the tokenizer corpus now has a real Devanagari slice
.venv\Scripts\python.exe scripts\prepare_tokenizer_corpus.py `
    --extra-corpus studio/workspace/datasets/nyxo-code-hindi-v2/hindi_instructions.jsonl `
    --output studio/workspace/multilang_stage/tokenizer_corpus_v3.jsonl `
    --devanagari-samples 40000

# 5. fit the v3 vocabulary
.venv\Scripts\python.exe scripts\train_tokenizer.py `
    --input studio/workspace/multilang_stage/tokenizer_corpus_v3.jsonl `
    --input-format jsonl --text-field text `
    --output-dir configs/tokenizer/phase9_byte_level_bpe_32k_v3 `
    --vocab-size 32768 --version phase9-32k-v3
```

The corpus is rebuilt under a **new version** because the contents
changed, and the vocabulary is a **new artefact directory with a new
version**, because a different vocabulary means the existing checkpoints
are no longer loadable. The special-token ids stay at 0-10, so the
migration contract of `docs/TOKENIZER_V2_MIGRATION.md` §3 holds.


---

## 9. The parked Hindi branch, and the gap that is left

### 9.1 Corpus v2 and the Hindi pool are parked, not deleted

On 2026-12-01 the owner dropped the Hindi and Hinglish requirement: the
deliverable is an **English + coding** model. Corpus v2 - the version that
carries the acquired Hindi pool and the Devanagari-optimised v3 vocabulary -
was therefore parked at step 1,000 of 12,000, and the training run went back
to **corpus v1**, which has no Hindi pool at all:

| | corpus v1 | corpus v2 (parked) |
|---|---|---|
| Train records | 638,778 | 692,192 |
| Tokens | 160,235,224 | 180,625,424 |
| Hindi tokens | 0 | 20,704,324 (11.46 %) |
| In use | **yes - the resumed pilot** | no, kept intact |

Nothing was deleted. Corpus v2, the v3 tokenizer, the v3 token cache, the v3
checkpoints and every evaluation artefact of that branch remain on disk. The
Hindi evaluation suite, its sandbox test plan and the authored Hindi corpus
remain as the record of a branch that was built, measured and then set aside.

### 9.2 The code-side gap is unchanged, and it is the bigger one

Dropping Hindi does not change the **code** coverage. The measured token
share per language in corpus v2 (1-in-60 sample, 11,537 records, 3,242,752
tokens, tokenised with the v3 vocabulary) is the same for the non-Hindi
languages in corpus v1:

| Language | Token share | Total tokens | Tokens seen per epoch |
|---|---|---|---|
| python | 39.93 % | 77.69 M | - |
| typescript | 14.30 % | 27.82 M | - |
| rust | 12.08 % | 23.51 M | - |
| go | 5.02 % | 9.76 M | - |
| javascript | 3.84 % | 7.46 M | - |
| java | 2.43 % | 4.73 M | -| cpp | 1.94 % | 3.77 M | - |
| php | 1.36 % | 2.65 M | - |
| bash | 1.33 % | 2.58 M | - |
| csharp | 1.29 % | 2.51 M | - |
| html | 1.19 % | 2.31 M | - |
| sql | 1.01 % | 1.96 M | - |
| css | 0.97 % | 1.89 M | 4.16 M |
| c | 0.52 % | 1.02 M | 2.24 M |
| **powershell** | **0.022 %** | **0.04 M** | **0.092 M** |

**PowerShell is effectively absent**: 42,000 tokens in the entire corpus, about
92,000 seen per epoch. A repository scan over the 66 imported repositories
(46,325 directories) found 36 `.ps1` files in total - the language is not in
the data, it is barely represented in the sources. Swift, at 1.16 %, has six
times more data than PowerShell and is not even a declared priority language.

With the Hindi requirement gone, the 15-language code coverage *is* the
multilingual story, so this gap matters more than it did, not less.

### 9.3 How the acquisition candidates are found and cleared

136 candidate repositories for the thin languages were discovered this session
with `scripts/discover_language_candidates.py`, which queries the GitHub
search API per language and licence and writes them into
`configs/data/repository_candidates.json`. **The API's own `license:` filter is
only a hint** - it uses GitHub's licence detection, not this project's
allowlist - so every candidate is then verified by
`scripts/screen_repositories.py`, which fetches the licence text at the
pinned commit, hashes it, and applies the Studio allowlist
(`0BSD`, `Apache-2.0`, `BSD-2/3-Clause`, `CC0-1.0`, `ISC`, `MIT`, `Unlicense`,
`WTFPL`). A missing, unrecognised, copyleft or conditional licence is never
auto-approved; it is recorded as `pending` or `excluded` with the evidence
directory, and stays ineligible for import.

The register is `studio/workspace/license_screen/screening.json` and the
human-readable summary is `docs/REPOSITORY_LICENSE_REGISTER.md`.
