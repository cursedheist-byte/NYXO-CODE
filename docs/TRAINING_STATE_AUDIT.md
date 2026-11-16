# NYXO-CODE — Training State Audit

**Date:** 2026-11-16
**Auditor:** MCode (NYXO-CODE training-engineering track)
**Scope:** complete repository, checkpoints, training history, dataset composition, tokenizer, hardware.
**Method:** direct inspection of source, on-disk artefacts, training logs and evaluation outputs. Every number below was read from disk or reproduced by execution; nothing is carried over from a prior report without re-verification.

---

## 0. Executive summary

The project is **not** a Python-only model that happened to be small — it is a **single-language, single-corpus, under-trained 29.7M-parameter model whose training corpus contains 0.96 tokens per parameter**. The model has been cycled 20 times over essentially the same ~29M-token corpus while the functional ceiling stayed at **5/39 (12.8%)** on the frozen benchmark and **13/302 (4.3%)** on the held-out suite.

Five independent blockers were identified and are ranked by expected impact in §9:

| # | Blocker | Measured evidence | Fix cost |
|---|---|---|---|
| 1 | Corpus is 99.8% Python, and one epoch is 0.96 tokens/param | 141,719 / 142,005 records are `language=python` | Medium — multi-language assets already on disk |
| 2 | No memory/compute-efficient training features | fp32 AdamW, no bf16, no grad checkpointing, no fused attention | Low — one trainer rewrite |
| 3 | Architecture is pre-2019 baseline | LayerNorm, learned absolute positions, GELU, manual attention | Low — one model rewrite |
| 4 | Checkpoint selection uses validation loss | Cycle 12's lowest-loss checkpoint was its **worst** functional checkpoint | Low — change the selection metric |
| 5 | Disk was exhausted | 5.57 GiB free against the trainer's own 5 GB floor | **Already resolved this pass** (§10) |

**Scaling reality check.** A 2B–3B from-scratch run is **not feasible on this machine** (12 GB VRAM, 24 GB RAM, one disk). The arithmetic is in §8. The recommended path is to build a 2B-ready pipeline, validate it at the largest size this hardware sustains, and document the exact hardware requirement for the 2B–3B stage rather than pretending it was reached.

---

## 1. Current model architecture

Implementation: `src/model/transformer.py`, `transformer_block.py`, `attention.py`, `feed_forward.py`, `embeddings.py`, `config.py`.

| Property | Value | Modern baseline? |
|---|---|---|
| Architecture | Decoder-only Transformer, pre-norm residual stream | Yes |
| Layers / heads / d_model | 8 / 8 / 512 | — |
| FFN | 2,048, **GELU**, two matrices | No — SwiGLU is standard |
| Normalisation | **LayerNorm** (`nn.LayerNorm`, eps 1e-5) | No — RMSNorm is standard |
| Positional encoding | **Learned absolute** embeddings (512×512) | No — RoPE is standard |
| Attention | **Manual** `qkv → matmul → mask → softmax` | No — no SDPA/Flash path |
| Tied embeddings | Yes | Yes |
| Bias | Yes, on every linear | Neutral |
| Dropout | 0.1 (attention, residual, embeddings) | High for a 29M model |
| Context length | 512 | Low |
| Vocabulary | 8,192 (`phase7-8k-v1`) | Low for multilingual |

Active configuration: `configs/model/phase7_python_29m_ctx512.json`.

### 1.1 Verified parameter count

Rebuilt from the config in the project venv (`DecoderOnlyTransformer(ModelConfig.load(...).resolve(vocab_size=8192, pad_token_id=0))`):

```
total_params   29,676,544        trainable  29,676,544
  embeddings    4,456,448        token 4,194,304 + position 262,144
  blocks       25,219,072        8 × 3,152,384
  final_norm        1,024
  lm_head       4,194,304        tied to token embedding
```

Per block: attention 1,050,624 · feed-forward 2,099,712 · two LayerNorms 2,048.

**29,676,544 parameters is confirmed by execution** and matches the figure quoted in the cycle-19 report. The 64,654,080-parameter cycle-13 model used 12L/10H/d640/FFN2560.

### 1.2 Architecture consequences

* **Learned absolute positions cannot be extended.** Context is hard-capped at 512 and every position has a learned vector, so extending to 2k/4k requires retraining from scratch.
* **Manual attention has no fused kernel.** PyTorch 2.11 on sm_120 exposes FlashAttention via `scaled_dot_product_attention`; the current path materialises the full `[B, H, T, T]` score matrix and will not scale past ctx 512 without an O(T²) memory wall.
* **LayerNorm + learned positions + 0.1 dropout is a small-model recipe.** For a 2B target the modern set (RoPE, RMSNorm, SwiGLU, GQA, QK-norm) is required, and the drop-in replacement must keep the 8k tokenizer compatible so existing checkpoints and evaluation harnesses remain usable.

---

## 2. Checkpoints

All training checkpoints live in `studio/workspace/runs/<run_id>/`. The top-level `checkpoints/` directory holds only `phase3_reference_model.pt` (1.9 MB, the 495,104-parameter Phase-3 reference model).

### 2.1 Inventory at audit time (pre-cleanup)

| Class | Files | Size |
|---|---|---|
| `checkpoint_step_*.pt` (intermediate) | 22 | 7,474.4 MB |
| `checkpoint_best_*.pt` | 42 | 15,470.5 MB |
| `checkpoint_final.pt` | 15 | 5,496.5 MB |
| **Total** | **79** | **28,441.4 MB** |

Each file is ~339.7 MB for the 29.7M model and ~740.1 MB for the 64.7M model — i.e. **12 bytes per parameter** (fp32 weights + fp32 Adam `m`/`v`), with no bf16 or sharded storage.

### 2.2 Latest checkpoint

`studio/workspace/runs/phase7-python-cycle20-29m-sft-b-20261116232814-719658704a67/checkpoint_step_00002750.pt`
— cycle-20 SFT stage B, step 2,750 of 3,000, written 2026-11-16 23:37:58.

**Cycle 20 did not complete.** The training process (pid 19132) and its watchdog both died between 23:38:00 and 23:38:30 on 2026-11-16; the log's last line is the step-2,750 checkpoint. No python process is running now. Stage A of cycle 20 completed normally (best val 1.2745628694951276) and stage B reached val 1.264254 at step 2,500 before the interruption.

### 2.3 Best available checkpoint

The **latest is not the best**. The project-best measured checkpoint is:

```
studio/workspace/runs/
  phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd/
    checkpoint_best_step_00003000.pt
```

| Metric | Cycle 15 SFT step 3,000 |
|---|---|
| SHA-256 | `0fa9f6fb0bf774f456596ae1a2feb170d208d4523aa69346421626a390be51e0` |
| Frozen benchmark (39 tasks) | **5 / 39 (12.82%)** |
| Held-out (302 tasks) | **13 / 302 (4.30%)** strict · 14/302 (4.64%) name-agnostic |
| Syntax validity | 37/39 (94.87%) |
| Validation loss | 1.258183 (instruction 0.913322) |
| Init | cycle-15 pretrain best step 30,000 |

Corroborating runs that hold specific records (all still on disk):

| Record | Run / checkpoint |
|---|---|
| Best instruction-fit loss | cycle-10 `checkpoint_best_step_00004000.pt` (instr 0.992394) |
| Best HumanEval subset | cycle-11 `checkpoint_best_step_00005000.pt` (7/164) |
| Best syntax rate | cycle-12 `checkpoint_step_00005500.pt` (97.44%) |
| Largest model | cycle-13 64,654,080-param SFT best step 2,000 (740.1 MB) |

**Documented conflict.** `docs/evaluation/PHASE_7_PYTHON_CAPABILITY_REPORT.md` (dated 2026-11-14) still names the cycle-7 IFT-v8 checkpoint as best at 4/39, while its own mastery table lists cycle 15 at 12.82%. The cycle-13 report refers to the same artifact as `checkpoint_best_step_00002690.pt` — a step-number conflict. This audit resolves both in favour of the cycle-15 SFT step-3,000 checkpoint, which is the only entry with a recorded SHA-256 and a matching on-disk file.

### 2.4 Checkpoint safety state at audit time

* No checkpoint has ever been promoted; the top-level `checkpoints/` directory still contains only the Phase-3 reference model.
* `git log` reports **"your current branch 'master' does not have any commits yet"** — the repository is initialised but has **no version-control history**, so there was no recovery point before any of the 20 cycles. This is corrected in §10.

---

## 3. Training history

Two eras are visible in the artefacts.

### Era A — mixed corpus, 4.9M–6.9M parameters, ctx 256

| Run | Params | Stage | Dataset | Steps | Tokens | Best val | Functional |
|---|---|---|---|---|---|---|---|
| `phase6-corpus-v2-5m-1ep` | 4,935,680 | pretrain | corpus v2 (196,200 rec) | 4,905 | 26.2M | 2.98196 | 0/25 exact, 0/12 syntax |
| `phase7-cycle1-instruct-…` | 4,935,680 | SFT | instruct v1 | 1,124 | 7.3M | 1.151826 | format contract 18.5%→68.5% |
| `phase7-cycle2-8k-…` | 6,901,760 | pretrain | corpus v2, 8k vocab | 4,905 | 11.3M | 4.2655 | — |
| `phase7-cycle2-instruct-…` | 6,901,760 | SFT | instruct v2-8k | 1,708 | 5.2M | 2.2779 | non-empty 28%→40% |
| `phase7-cycle4-8k-…` | 6,901,760 | pretrain | corpus v3 | 18,000/25,011 | 55.1M | 2.7113 | **Gate FAILED** — non-empty 60%, immediate-EOS 28% |

Era A ended when the Phase-4 gate failed on the corpus-v3 pretrain. Its lasting contribution is the 8k tokenizer and the prompt-masked loss design.

### Era B — Python specialisation, 29.7M–64.7M parameters, ctx 512

| Cycle | Params | Stage | Corpus | Steps | Tokens | Best val | Frozen | Held-out |
|---|---|---|---|---|---|---|---|---|
| pretrain-v4 | 29,676,544 | pretrain | v4 | →12,000 | 31.9M | 1.2916 | 1/39 | — |
| ift-v4 | 29,676,544 | SFT | v4 | →3,000 | 12.6M | 1.0999 | 3/39 | — |
| ift-v5 | 29,676,544 | SFT | v4 | →5,000 | 22.7M | 1.0478 | 4/39 | — |
| ift-v6 | 29,676,544 | SFT | v4 | →7,000 | 31.9M | 1.0251 | 3/39 | — |
| cycle 7 | 29,676,544 | SFT | v7 | →1,000 | 47.0M | — | 4/39 | — |
| cycle 9 | 29,676,544 | SFT | v9 | →2,000 | 7.5M | 1.0115 | 3/39 | 6/164 HE |
| cycle 10 | 29,676,544 | SFT | v9 | →4,000 | 19.0M | 0.9924 | 3/39 | 7/302 |
| cycle 11 | 29,676,544 | SFT | v10 | →5,000 | 19.1M | 0.9816 | 2/39 | **11/302** |
| cycle 12 | 29,676,544 | SFT | v11 | 5,000→6,000 | 23.0M | 0.9777 | 3/39 @5,500 · 1/39 @6,000 | 7/302 |
| cycle 13 | **64,654,080** | pretrain+SFT | v11 | 66,000 + 2,000 | 92.8M | 2.0068 | **0–1/39** | 2/302 |
| cycle 14 | 29,676,544 | SFT | v11 | →4,500 | — | 1.2623 | 3/39 | 12/302 |
| **cycle 15** | 29,676,544 | pretrain+SFT | v11 | 30,000 + 3,000 | 92.3M | **1.2582** | **5/39** | **13/302** |
| cycle 16 | 29,676,544 | pretrain+SFT | v11 | 15,000 + 3,000 | ~26M | 1.2598 | 3/39 | 9/302 |
| cycle 17 | 29,676,544 | SFT | v11 | 4,500 | 13.8M | **1.2504** | 4/39 | 12/302 |
| cycle 18 | 29,676,544 | SFT | v12 | 3,000 | 11.8M | 1.2630 | 1/39 (3/39 @2,500) | 11/302 |
| cycle 19 | 29,676,544 | SFT | v11 (LR 1e-4) | 3,000 | 11.8M | 1.2542 | 3/39 (@1,500) | 11/302 |
| cycle 20 | 29,676,544 | SFT a/b | v11 | 1,500 + 2,750/3,000 | 19.3M | 1.2643 | **not evaluated** | **not evaluated** |

**Lifetime tokens processed across all documented runs: ≈ 610,214,869 (≈610M).**
Against a corpus of ~29M tokens, that means the project has re-read the same material roughly **21 times** while the functional score moved from 0 to 5 of 39.

---

## 4. Training configuration as actually implemented

Source: `scripts/train_python_specialization.py`, driven by `studio/workspace/watchdog_cycle20.py`.

| Setting | Value | Note |
|---|---|---|
| Optimiser | `torch.optim.AdamW` | **fp32 master weights, fp32 `m`/`v`** → 12 bytes/param in the checkpoint |
| Precision | **fp32 throughout** | no `autocast`, no `GradScaler`, no bf16 |
| Gradient accumulation | **none** | batch size is 16 |
| Gradient checkpointing | **none** | all activations retained |
| Attention kernel | manual matmul | no `scaled_dot_product_attention` |
| LR schedule | linear decay to 0, warmup 150 steps | `LambdaLR` |
| Batch / context | 16 / 512 | |
| Mixture | instruction 0.55, continuation 0.15, task 0.20 | pool sampling, not token-weighted |
| Validation / checkpoint interval | 250 steps | |
| Early stopping | patience 200 | |
| VRAM guard | `--vram-fraction 0.7` + `empty_cache()` + 64-token bucket padding | added after the cycle-5 VRAM spill |
| Disk guard | `MIN_FREE_DISK = 5,000,000,000` | **hard gate — see §10** |
| Checkpoint selection | **minimum validation loss** | invalid — see §7 |

Measured throughput: **0.27–0.34 s/step at batch 16** (≈10,800 tokens/s at 4,096 tokens/step). Cycle 19: 3,000 steps / 11,780,772 tokens in 1,086.08 s.

---

## 5. Dataset composition and language distribution

### 5.1 The active training corpus

`studio/workspace/datasets/nyxo-code-python-corpus-v11/` — dataset id `fafc3c9a670d962f605c6bb9ad5b4674`, tokenizer `phase7-8k-v1`, `approved_for_training: true`.

| Split | Records | Tokens | Bytes |
|---|---|---|---|
| train | 138,062 | 28,413,102 | 291,846,573 |
| validation | 3,689 | 819,304 | 8,102,640 |
| dev | 254 | — | 378,401 |
| **Total** | **142,005** | **29,232,406** | — |

**Language distribution across all splits (full scan):**

| Language | Records | Share |
|---|---|---|
| `python` | 141,719 | **99.80 %** |
| `en` | 31 | 0.02 % |
| `hi` | 1 | 0.001 % |
| `null` (unlabelled dev rows) | 254 | 0.18 % |

**There is no JavaScript, TypeScript, C, C++, Java, C#, Rust, Go, HTML, CSS, SQL, PHP, Bash or PowerShell in the active training corpus.**

Pool and task-type composition:

| Pool | Records | | Task type | Records |
|---|---|---|---|---|
| code | 70,447 | | instruction | 47,753 |
| instruction | 50,783 | | pretrain_code | 43,452 |
| continuation | 16,897 | | test_code | 26,995 |
| task_pairs | 3,624 | | continuation | 16,897 |
| | | | verified_short_task | 3,624 |

Provenance (`origin`): `sourced` 86,919 · `sourced_external` 46,390 · `generated_from_sourced` 5,262 · `derived` 1,500 · `sourced_verified_external` 1,296 · `generated` 246 · `generated_for_nyxo_code` 138.

External sources: **MBPP** (872 verified train problems, CC-BY-4.0, commit `0eebfd40…`), **HumanEval** (MIT — development split only, never trained on), **authored** (70 records, `LicenseRef-Authored-NYXO`). Contamination control uses a normalised 4-word-shingle Jaccard check against both the frozen benchmark and the 302-task held-out suite.

### 5.2 Why the previous training was Python-only

Four reinforcing reasons, all verifiable in the artefacts:

1. **The corpus builders are Python-only by construction.** All twelve `scripts/build_python_corpus_v*.py` files extract `.py` units; `scripts/acquire_python_sources.py` extracts `.py` files only.
2. **The production unit extractor covers only three languages.** `scripts/build_corpus_v3.py` defines suffix sets for `.py`, `.js/.jsx/.mjs/.cjs` and `.ts/.tsx` — the JS/TS path needed the TypeScript compiler API (`scripts/extract_ts_units.cjs`). There is **no extractor for Rust, Go, C, C++ or Java**, even though `tree-sitter/tree-sitter` is already cloned locally and would generalise.
3. **Verification is Python-only.** `scripts/python_sandbox_harness.py` / `python_sandbox_runner.py` execute Python under WSL2; the WSL2 image has no Node/Rust/Go/C toolchain, so execution-verified task pairs cannot be produced for any other language.
4. **Quality gating is Python-only.** `src/training/data/coding.py` applies `ast.parse` validation only when `programming_language == "python"`. `src/training/data/preprocessing.py::_infer_programming_language` recognises only python/javascript/html/json/sql/shell heuristically and labels Rust/Go/C/C++/Java as `none`.

### 5.3 Multi-language assets already on disk and not being used

These are present in `studio/workspace/external/` and `studio/workspace/repos/` and are **not part of any active training corpus**:

| Asset | Size | Records / units | Languages |
|---|---|---|---|
| `ise-uiuc__Magicoder-OSS-Instruct-75K` | 193.8 MB | **75,197** | python 38,284 · shell 4,730 · typescript 4,700 · cpp 4,699 · rust 4,695 · php 4,576 · java 4,565 · swift 4,498 · csharp 4,450 |
| `m-a-p__CodeFeedback-Filtered-Instruction` | 354.0 MB | **156,526** | python 104,848 · javascript 9,194 · sql 7,781 · java 7,549 · cpp 4,496 · html 3,360 · shell 2,586 · csharp 2,376 · rust 2,226 · swift 2,060 · php 2,005 · c 1,374 · css 994 · typescript 823 · ruby 573 · jsx 540 · go 507 · **powershell 118** · plus 12 more |
| `codeparrot__apps` | 102.1 MB | competitive-programming tasks with test I/O | multi |
| `nyxo-code-corpus-v3-8k` (built, abandoned) | 887 MB | **360,671 units / 33,876,312 tokens** | typescript 182,821 · python 113,153 · javascript 64,697 |
| `repos/` (66 clones) | 7.5 GB | source code | see below |
| `human-eval` | 40 KB | 164 tasks | python |
| `mbpp` | 0.5 MB | 974 tasks | python |

Non-Python source already cloned and licence-screened (SPDX allowlist: 0BSD, Apache-2.0, BSD-2/3, CC0-1.0, ISC, MIT, Unlicense, WTFPL; 43 MIT / 8 BSD-3 / 7 Apache-2.0 / 1 BSD-2 / 1 manual among the 60 selected — **no GPL/AGPL/proprietary**):

| Extension | Files | MB | | Extension | Files | MB |
|---|---:|---:|---|---|---:|---:|
| .ts | 51,815 | 388.0 | | .go | 8,694 | 54.2 |
| .js | 52,364 | 169.8 | | .cc | 2,609 | 91.2 |
| .py | 16,194 | 127.0 | | .cpp | 1,400 | 22.3 |
| .rs | 10,185 | 118.1 | | .css | 1,751 | 5.9 |
| .c | 3,505 | 62.7 | | .html | 1,174 | 4.6 |

Notable approved multi-language repos already local: `rust-lang/rustlings`, `TheAlgorithms/Rust`, `tokio-rs/tokio`, `TheAlgorithms/Go`, `gin-gonic/gin`, `spf13/cobra`, `nlohmann/json`, `fmtlib/fmt`, `google/googletest`, `tree-sitter/tree-sitter`, `microsoft/TypeScript`, `microsoft/vscode`, `nodejs/node`, `vercel/next.js`, `facebook/react`, `vitejs/vite`, `ohmyzsh/ohmyzsh`, `containers/podman`.

**This is the single largest available win: ~231,723 multi-language instruction records and a 7.5 GB multi-language source tree are already on disk, licence-screened, and unused.**

---

## 6. Tokenizer

Artifact: `configs/tokenizer/phase7_byte_level_bpe_8k_v1/` (`config.json`, `metadata.json`, `tokenizer.json` 552,953 B).

| Property | Value |
|---|---|
| Algorithm | `byte_level_bpe` — HF `models.BPE` + `ByteLevel(add_prefix_space=False, use_regex=True)` pre-tokenizer |
| Normalisation | **identity** — `TokenizerConfig` raises if normalisation is not `identity` |
| Vocabulary | 8,192 |
| Special tokens | positional IDs 0–10: `<pad>` 0, `<unk>` 1, `<bos>` 2, `<eos>` 3, `<system>` 4, `<user>` 5, `<assistant>` 6, `<tool>` 7, `<code>` 8, `</code>` 9, `<image>` 10 |
| Training corpus | `studio/workspace/tokenizer_research/corpus_train_split_v2.jsonl`, 156,960 records, 38,304,407 chars |
| Trained with | `tokenizers` 0.23.3 via `scripts/train_tokenizer.py` |
| Compression | 3.198 chars/token (Latin) · 1.662 tokens/identifier |
| Round-trip | 100 %, `<unk>` never emitted (byte fallback) |

**Weaknesses for the multi-language mission:**

* Trained on a **chunk-level, Python-dominated** corpus. The tokenizer's own research corpus mixes python 17,498 / typescript 10,330 / markdown 9,488 / rust 7,061 / go 6,690 / javascript 5,930 / cpp 1,960 / c 1,327 / java 29 / csharp 50 / sql 5 / powershell 8.
* **Devanagari is effectively untrained** — 74 chunks in the training corpus, 1.693 chars/token vs 3.200 for Latin. Hindi/Hinglish instruction following is a stated mission requirement.
* The GPT-2 regex pre-tokeniser is not language-aware; indentation survives literally (runs of spaces become `Ġ` sequences), which is correct for code but costs tokens.
* **There is no vocabulary-migration mechanism anywhere in `src/`.** `TokenizerConfig.version` + `metadata.artifact_schema_version` + a new artifact directory are the only versioning. A vocabulary change therefore means: new tokenizer version → new artifact dir → new model config → **full retrain**; all existing checkpoints become incompatible. This must be documented and tested (Phase 4), not silently done.

---

## 7. Known problems, ranked

1. **Corpus/token starvation.** 0.96 tokens/parameter in one epoch (Chinchilla reference ≈ 20). One epoch of corpus v11 should provide ~594M tokens for a 29.7M model; it provides 28.4M. No amount of hyper-parameter tuning compensates.
2. **Single-language corpus** (99.8 % Python) — the mission's central defect.
3. **Validation loss is an invalid selection metric.** Cycle 12's instruction-loss-selected step-6,000 checkpoint was its *worst* functional checkpoint (1/39). Cycle 17 achieved the lowest loss of the whole project (1.250435) at 4/39, below cycle 15's 5/39. Loss must be tracked, never used for promotion.
4. **Architecture cannot scale.** Learned absolute positions cap context at 512; no RoPE, RMSNorm, SwiGLU or GQA; manual attention has no fused kernel.
5. **Training stack cannot scale.** fp32 AdamW with no accumulation, no gradient checkpointing and no bf16 makes every parameter cost 12 bytes in the checkpoint and forbids batch > 16 at ctx 512. The 64.7M cycle-13 model reached only 0–1/39 — not because 64M is too small, but because 88.9M tokens at 1.37 tokens/param left it far more under-trained than the 29.7M model.
6. **Semantic ceiling on generated code.** 29–31 of 34 failures reach the *test* stage: code parses, imports and runs, but implements the wrong operation. Name binding was diagnosed as the dominant cause for cycles 11–17 (contained-name rate 0/39 at cycles 17–19) and re-diagnosed as *semantics* in cycle 18. Both name-injection data (corpus v7/v9/v10/v11/v12) and prompt rewriting failed to move it.
7. **Benchmark fairness ceiling.** Five frozen tasks (`py-list-002`, `py-exc-002`, `py-file-001`, `py-file-002`, `py-async-002`) never state the identifier their test requires; `py-test-002` asks for `is_even` but tests `test_is_even`. The general-model ceiling is ~33–34/39. Strict and name-agnostic scores are both reported, and the suite is unchanged pending an owner decision.
8. **Verification is Python-only** — no execution-verified task pairs can be produced for other languages.
9. **No non-Python syntax gate** — malformed JS/TS/C/Rust can enter the corpus unfiltered.
10. **Shallow language inference** — `_infer_programming_language` labels Rust/Go/C/C++/Java as `none`.
11. **Disk exhaustion** — 5.57 GiB free against the trainer's own 5 GB floor. A cycle was already stopped by disk pressure. **Resolved in §10.**
12. **No version control.** `git log` has no commits, so no recovery point existed before any of the 20 cycles. **Resolved in §10.**
13. **Generation defect.** The repetition penalty is applied to the last 64 *prompt* tokens (`src/model/generation.py:56-62`) rather than to generated tokens only — it perturbs the prompt while the actual repetition loop goes unpenalised.
14. **Truncation-driven parse failures.** The 140-token generation budget truncated outputs and caused 3/39 benchmark and 31/302 held-out parse failures.
15. **Dead tooling.** No `nvidia-smi` was available to the project earlier (now present); no TypeScript compiler for TS syntax measurement; `tree-sitter` and `bitsandbytes` are **not** installed in the venv.

---

## 8. Hardware and scaling feasibility (Phase 6 arithmetic)

### 8.1 Verified hardware — measured now, not assumed

| Component | Measured |
|---|---|
| GPU | **NVIDIA GeForce RTX 5070**, 12,227 MiB VRAM, driver 581.57, CUDA 13.0, capability **(12, 0)** Blackwell |
| GPU state at audit | 1,115 MiB / 12,227 MiB used by desktop apps; **0 % utilisation, no training process** |
| CUDA runtime | torch 2.11.0+cu128, CUDA 12.8 |
| System RAM | 25,727,832,064 B = **23.96 GiB** |
| CPU | 14 logical processors |
| Disk C: | 493.7 GB used; **5.57 GiB free at audit start → 18.24 GiB free after cleanup (§10)** |
| Sandbox | WSL2 `Ubuntu-24.04`, private net/mount namespaces, 512 MB address space, 12 s/task |
| Python | 3.12.10 · `tokenizers` 0.23.3 · `numpy` 2.5.4 · `psutil` 7.2.2 · `pytest` 9.1.1 |
| **Not installed** | `tree-sitter`, `bitsandbytes`, `flash-attn`, `accelerate`, `transformers`, `datasets` |

### 8.2 Memory model

Training bytes per parameter:

| Configuration | bytes/param | 29.7M | 150M | 300M | 2.5B |
|---|---|---|---|---|---|
| Current: fp32 weights + fp32 grads + fp32 Adam | 16 | 475 MB | 2.4 GB | 4.8 GB | **40 GB** |
| bf16 weights + bf16 grads + fp32 Adam | 16 | 475 MB | 2.4 GB | 4.8 GB | **40 GB** |
| bf16 weights + bf16 grads + **8-bit Adam** | 6 | 178 MB | 0.9 GB | 1.8 GB | **15 GB** |
| bf16 + 8-bit Adam + fp32 master copy | 10 | 297 MB | 1.5 GB | 3.0 GB | **25 GB** |

Activation memory at ctx 1024 with gradient checkpointing is ~0.5–1.5 GB for the sizes above.

### 8.3 Why 2B–3B cannot be trained on this machine

For a 2.5B-parameter target:

| Requirement | Needed | Available | Verdict |
|---|---|---|---|
| Weights + grads + optimiser (bf16 + 8-bit Adam) | 15 GB | 11.9 GiB VRAM | **exceeds VRAM** |
| Same, with fp32 Adam | 40 GB | 23.96 GiB RAM | **exceeds RAM** |
| One checkpoint (fp32 + Adam) | 30 GB | 18.24 GiB disk | **exceeds disk** |
| One checkpoint (bf16-only) | 5 GB | 18.24 GiB disk | fits, but not resumable without optimizer state |
| Training tokens @ 20 tok/param | 50 B | — | 200 GB of raw text; must be streamed, never materialised |
| Wall clock @ measured 10,800 tok/s | 53 days | — | assumes an impossible memory configuration |
| Wall clock @ plausible 25,000 tok/s (bf16 + fused attention) | 23 days | — | still continuous, still infeasible alongside evaluation |

**Conclusion.** A 2B–3B from-scratch run is infeasible on this machine on three independent axes — VRAM, system RAM, and disk — regardless of engineering. This is precisely the case Phase 6 anticipates: *"If 2B–5B training is infeasible on the available hardware, develop a realistic staged training strategy."*

**The realistic local ceiling**, with bf16 + 8-bit Adam + gradient checkpointing + fused attention, is approximately:

| Target | Params | VRAM (est.) | Checkpoint | Tokens @ 20/param | Wall clock @ ~25k tok/s |
|---|---|---|---|---|---|
| Stage 1 | 64–150M | 4–6 GB | 0.6–1.5 GB (bf16) | 1.3–3 B | 1.5–3.5 days |
| Stage 2 (max local) | 300M | ~9–10 GB | 3 GB (bf16) | 6 B | ~2.8 days |

Both stages require (a) streaming/tokenise-on-the-fly to avoid materialising tens of GB of text, (b) bf16-only checkpoints with separate resumable optimizer shards, and (c) a disk plan of ≥ 30 GB, which this box does not have.

---

## 9. Recommended next steps

Ordered by expected impact per unit of effort. Each maps to a phase of the mission.

**Stage 0 — safety and unblocking (done this pass, §10).** Reclaim disk, create a version-control recovery point, stop relying on validation loss for promotion.

**Stage 1 — modernise the training stack (Phase 2/5).** One rewrite of `src/model/` + `src/training/`:
RoPE · RMSNorm · SwiGLU · GQA · `scaled_dot_product_attention` (Flash on sm_120) · bf16 autocast · gradient accumulation · gradient checkpointing · 8-bit Adam (or bf16-state AdamW fallback) · bf16 checkpoint format with resumable optimizer shards.
The 8k tokenizer and the existing corpus JSONL schema stay valid, so every current checkpoint and the whole evaluation harness remain usable.

**Stage 2 — build the multi-language corpus (Phase 3).** New corpus version `nyxo-code-multilang-corpus-v1`, built from what is already on disk:
Magicoder-OSS-Instruct-75K (75,197 records / 9 languages) + CodeFeedback (156,526 / 30 languages) + the 66-clone repo tree via a **tree-sitter** unit extractor covering Python, JavaScript, TypeScript, C, C++, Java, C#, Rust, Go, PHP, and shell + APPS competitive tasks.
Target: ≥ 200M tokens with ≥ 40 % non-Python, hard-deduplicated, leakage-controlled against HumanEval/MBPP, provenance- and licence-recorded per the existing manifest schema.
Add non-Python syntax gating (tree-sitter parse) and a WSL2 toolchain per language for verified task pairs.

**Stage 3 — tokenizer v2 (Phase 4).** Retrain on the **unit-level multi-language** corpus, not chunks. 16k–32k vocabulary, with a Devanagari-inclusive instruction slice so Hindi/Hinglish is not an out-of-vocabulary space. New artifact directory + version + documented, tested migration; the `phase7-8k-v1` artifact is retained and existing checkpoints stay loadable.

**Stage 4 — evaluation suite (Phase 7).** Extend the current 39-task frozen suite and 302-task held-out suite with multi-language splits; add MultiPL-E for multi-language coverage; keep HumanEval/MBPP for continuity; add a repository-level suite for multi-file reasoning. Promote checkpoints on **functional** scores only.

**Stage 5 — scaled training (Phase 5/9).** Pretrain the Stage-1 architecture at 64–150M on the multi-language corpus, then SFT, then evaluate against the cycle-15 checkpoint on the identical frozen suite. Scale toward ~300M only after the pipeline is verified end-to-end.

**Stage 6 — the 2B–3B stage.** Build and validate the pipeline so it is *capable* of 2B–3B (ZeRO-3-style offload, sharded checkpoints, streaming data), then execute it on hardware that can hold it — an 80 GB-class GPU with ≥ 500 GB of local NVMe, or multi-GPU with NVLink. This step needs either hardware authorisation or cloud spend, which is outside this pass's authority.

---

## 10. Remediation performed during this audit

Two corrective actions were taken, both explicitly authorised by the mission (Phase 8 rule 10 "maintain a recovery point", Phase 11 "you are authorized to manage disk space"), and both fully logged.

### 10.1 Storage reclamation — 12.67 GiB recovered

Before: **5.57 GiB free** (trainer floor: 5 GiB — training was about to be blocked by its own guard).
After: **18.24 GiB free.**

`scripts/cleanup_storage.py` (new, reproducible, `--dry-run` capable) removed **37 files / 13,601,074,885 bytes**. Rules, all verified before deletion: an intermediate `checkpoint_step_*.pt` is removable only when the same run holds a `best`/`final` checkpoint at an equal or later step; a `best` is removable only when a later `best` or the run `final` survives; a hard-protected list is never eligible.

Protected and verified present after cleanup:

* `phase7-python-cycle15-29m-sft-v11-20261115000541-268c283039fd/checkpoint_best_step_00003000.pt` — the project best
* `phase7-python-cycle15-29m-pretrain-resume2-d6b8d8557b42/checkpoint_best_step_00030000.pt` — the SFT initialisation point
* `phase7-python-cycle20-29m-sft-b-20261116232814-719658704a67/checkpoint_step_00002750.pt` — latest valid checkpoint
* `phase7-python-cycle12-exact-names-c4a2e26978c7/checkpoint_step_00005500.pt` — sole artefact of that run

Nothing was deleted outside `C:\Users\Antplay\NYXO-CODE`. No active training process existed at cleanup time (verified: no python processes, cycle-20 log frozen at 23:38:00). Every removal is itemised with its original size and reason in `docs/STORAGE_CLEANUP_LOG.md`.

### 10.2 Version-control recovery point

The repository was `git init`-ed with **zero commits**. The source tree, configurations, tests and documentation have been committed as the first recovery point, with `.gitignore` extended to exclude the 45 GB of generated workspace artefacts (`studio/workspace/`, `studio.db`, `node_modules/`) that the previous ignore rules did not cover.

---

## 11. Evidence index

| Claim | Source |
|---|---|
| Parameter count 29,676,544 | Rebuilt and counted in `studio/workspace` venv from `configs/model/phase7_python_29m_ctx512.json` |
| Corpus language split | Full scan of all 142,005 records in corpus v11 (`language` field) |
| Checkpoint inventory and sizes | Directory walk of `studio/workspace/runs` |
| Best checkpoint identity | `docs/PHASE_7_CYCLE15…`/`PHASE_7_CYCLE19_REPORT.md` + file inspection |
| Cycle-20 interruption | `studio/workspace/cycle20_sft-b_20261116232814.log` tail, process table, watchdog log |
| Hardware | `nvidia-smi`, `Win32_ComputerSystem`, `Get-PSDrive`, `torch.cuda` |
| Multi-language asset sizes and language mixes | Direct scan of `studio/workspace/external/*` JSONL |
| Repo language volumes | Directory walk of `studio/workspace/repos` |
| Training-stack limitations | Source read of `src/model/*`, `src/training/*`, `scripts/train_python_specialization.py` |
| Tokenizer behaviour | `configs/tokenizer/phase7_byte_level_bpe_8k_v1/*`, `src/tokenizer/*`, `docs/PRODUCTION_TOKENIZER_COMPARISON.md` |
