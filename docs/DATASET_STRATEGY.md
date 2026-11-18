# NYXO-CODE — Multi-Language Dataset Strategy

**Date:** 2026-11-17
**Dataset version:** `nyxo-code-multilang-corpus-v1`
**Status:** built; statistics filled in from `statistics.json` after assembly.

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
| **Contamination** | a 4-word shingle inverted index over HumanEval (MIT), MBPP (CC-BY-4.0) and the 302-task held-out suite; a record is dropped when its shingle overlap with any protected item reaches 0.60, or on exact normalised match |
| **Exact duplicates** | SHA-256 over whitespace-normalised, case-folded response text |
| **Near duplicates** | length-bucketed neighbour comparison within each (language, source) group, Jaccard ≥ 0.85 over token sets |
| **Split isolation** | repository-level: a repository never appears in two splits |
| **Provenance** | every record carries its source, licence and origin; the manifest follows the existing schema |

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
| **Candidates** | **625,259** | — |
| Exact duplicates (SHA-256 over normalised text) | 553,550 | 71,402 |
| Contamination (4-word shingle index) | 553,550 | 20 |
| Near duplicates (length-bucketed Jaccard ≥ 0.85) | **549,370** | 4,180 |
| Split: train / validation / dev | **527,645 / 16,414 / 5,311** | — |

### 4.2 Language distribution — the headline change

| Language | Records | Share | | Language | Records | Share |
|---|---|---|---|---|---|---|
| python | 170,311 | 31.0 % | | bash | 6,762 | 1.2 % |
| typescript | 123,936 | 22.6 % | | php | 5,645 | 1.0 % |
| rust | 107,445 | 19.6 % | | csharp | 5,554 | 1.0 % |
| javascript | 43,415 | 7.9 % | | c | 5,155 | 0.9 % |
| go | 40,941 | 7.5 % | | swift | 4,922 | 0.9 % |
| java | 10,175 | 1.9 % | | html | 3,990 | 0.7 % |
| cpp | 8,243 | 1.5 % | | css | 2,009 | 0.4 % |
| sql | 7,711 | 1.4 % | | ruby / r / json / xml / perl / … | 1,839 | 0.4 % |

**35 languages, 69.0 % non-Python.** All 15 priority languages are present.
The Phase-7 corpus was 99.8 % Python with 4 languages in total.

### 4.3 Provenance

| Source | Records |
|---|---|
| `nyxo-code-repos` (tree-sitter units, 66 repos) | 361,697 |
| `m-a-p/CodeFeedback-Filtered-Instruction` (CC-BY-4.0) | 112,686 |
| `ise-uiuc/Magicoder-OSS-Instruct-75K` (MIT) | 74,987 |

### 4.4 Contamination screening in action

20 records were dropped for overlapping the protected sets. Every recorded
case is a CodeFeedback Python record with a 0.61–0.76 shingle overlap
against **both** HumanEval and the held-out suite — i.e. genuinely
HumanEval-derived problems republished in an instruction dataset. The
shingle index caught them; an exact instruction-string match would not have,
because the wording differs.

### 4.5 Phase-7 corpus vs Phase-8 corpus

| Metric | Phase-7 corpus v11 | Phase-8 corpus v1 |
|---|---|---|
| Records | 142,005 | **549,370** |
| Languages | 4 (99.8 % Python) | **35 (69.0 % non-Python)** |
| Instruction records | 50,783 | 187,673 |
| Code-unit records | 70,447 | 361,697 |
| Duplicate removal | exact hash only | exact hash + near-duplicate Jaccard |
| Contamination screening | instruction-string equality | 4-word shingle index over three protected sets |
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
| No Devanagari / Hinglish instruction data | the tokenizer-corpus scan found **2** Devanagari records in 527,645 | the mission requires informal Hindi instruction understanding, but every available corpus is English-only | author a Hindi/Hinglish instruction set; the tokenizer pipeline already reserves a Devanagari slice |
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
```

Each stage writes to `studio/workspace/multilang_stage/` and is independently
re-runnable; the assembly stage consumes the two stage files rather than
re-extracting.
