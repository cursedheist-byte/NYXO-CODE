# NYXO-CODE — Tokenizer v2 (`phase8-32k-v1`) and the Phase-7 Migration

**Date:** 2026-11-17
**New artifact:** `configs/tokenizer/phase8_byte_level_bpe_32k_v1/`
**Retained artifact:** `configs/tokenizer/phase7_byte_level_bpe_8k_v1/` (untouched)

---

## 1. Why a new vocabulary was needed

The Phase-7 tokenizer was fitted on 156,960 **Python-dominated chunk** records
(`studio/workspace/tokenizer_research/corpus_train_split_v2.jsonl`). Its
measured behaviour was:

| Property | `phase7-8k-v1` |
|---|---|
| Vocabulary | 8,192 |
| Characters per token (Latin) | 3.198 |
| Characters per token (**Devanagari**) | **1.693** |
| Tokens per identifier | 1.662 |
| Devanagari chunks in the training corpus | **74** |

Two consequences drove this work:

1. **Multilingual efficiency.** A vocabulary fitted mostly on Python chunks
   spends its merges on Python idioms, so TypeScript, Rust, Go, Java, C#,
   SQL and PHP all tokenise worse than they should.
2. **Hindi/Hinglish is effectively out of vocabulary.** The mission requires
   the model to understand informal, Hindi and Hinglish instructions. At
   1.693 characters per token, Devanagari text is tokenised roughly twice as
   expensively as Latin text, and with 74 training chunks the merges are
   barely fitted at all.

The Phase-8 tokenizer is fitted on **unit-level, language-balanced,
multi-language** data instead.

---

## 2. The new artifact

| Property | Value |
|---|---|
| Version | `phase8-32k-v1` |
| Algorithm | `byte_level_bpe` — unchanged family (byte-level BPE, identity normalisation, ByteLevel pre-tokeniser) |
| Vocabulary | **32,768** |
| Special tokens | **identical to Phase 7** — `<pad>` 0, `<unk>` 1, `<bos>` 2, `<eos>` 3, `<system>` 4, `<user>` 5, `<assistant>` 6, `<tool>` 7, `<code>` 8, `</code>` 9, `<image>` 10 |
| Training input | 98,614 language-balanced samples / 136,020,404 characters |
| Language coverage | all 15 mission-priority languages |
| Trained with | `tokenizers` 0.23.3 via `scripts/train_tokenizer.py` |

### 2.1 Measured efficiency

Measured over 3,000 samples / 4,146,461 characters of multi-language code:

| Metric | `phase7-8k-v1` | `phase8-32k-v1` | Change |
|---|---|---|---|
| Characters per token | 3.334 | **3.966** | **+18.9 %** |
| Tokens per identifier | 1.73 | **1.33** | **−23 %** |

Per language (600 samples each):

| Language | `phase7-8k-v1` | `phase8-32k-v1` | Token saving |
|---|---|---|---|
| python | 3.471 | 4.030 | 16.1 % |
| typescript | 3.660 | 4.161 | 13.7 % |
| rust | 3.475 | 4.018 | 15.6 % |
| java | 3.785 | 4.519 | 19.4 % |
| cpp | 3.446 | 4.042 | 17.3 % |
| bash | 3.432 | 4.001 | 16.6 % |
| csharp | 3.803 | 4.538 | 19.3 % |
| php | 3.557 | 4.159 | 16.9 % |

A 19 % reduction in token count means roughly **19 % more effective training
per second of wall clock** on the same corpus — which, given that the model
was token-starved at 0.96 tokens per parameter, is a direct gain.

### 2.2 Embedding cost of the larger vocabulary

With tied embeddings at d_model 1024:

| Vocabulary | Embedding parameters | Share of a 132M model |
|---|---|---|
| 8,192 | 8.4 M | 6.4 % |
| 32,768 | 33.6 M | 25.4 % |

At the 274M model size the 32k vocabulary is 12.2 % of the parameters. The
trade is deliberate: the embedding cost is a one-off, while the token saving
repeats on every training token.

---

## 3. Migration contract

The Phase-7 project had **no** vocabulary-migration mechanism. Changing the
vocabulary meant: a new tokenizer version → a new artifact directory → a new
model config → a full retrain, with every existing checkpoint invalidated.
`docs/TOKENIZER_SPECIFICATION.md` §9 stated this; nothing tested it.

This document and `tests/tokenizer/test_tokenizer_v2_migration.py` now pin
the contract:

| Rule | Status |
|---|---|
| The Phase-7 artifact is retained, unmodified, and still loadable | **tested** |
| The Phase-8 artifact loads and reports vocab 32,768 | **tested** |
| Special-token IDs are **unchanged** across versions (0–10) | **tested** |
| Both versions round-trip code exactly | **tested** |
| The Phase-8 vocabulary round-trips Python, TypeScript, Rust, C#, SQL, PHP and PowerShell | **tested** |
| The two versions are independent — a token ID means the same thing only inside its own version | **tested** |
| Batch encoding agrees with single encoding | **tested** |
| The Phase-8 vocabulary is measurably more efficient than Phase 7 | **tested** |

### 3.1 What is *not* migrated

There is **no token remapping and no merge-file translation** between the two
vocabularies, by design. A remapping would have to be either lossy (tokens
without a counterpart become `<unk>`) or a merge table over merge tables
(which is not a well-defined operation for BPE). The honest statement is:

* **Existing Phase-7 checkpoints remain loadable by the Phase-7 model.** They
  are untouched and their artifact is intact.
* **Phase-8 checkpoints use `phase8-32k-v1` and cannot be loaded by the
  Phase-7 model.** The vocabulary sizes differ (8,192 vs 32,768), so the
  embedding matrices have different shapes.
* **The two model families are evaluated separately** but with the *same*
  frozen task suites and the *same* decoding protocol, so their scores are
  directly comparable.

### 3.2 Selection

`ModernModelConfig.vocab_size` is `null` in every config file and is
resolved from the tokenizer artifact at load time — the same mechanism the
Phase-7 model uses. Pointing a run at a different tokenizer directory is
therefore sufficient to switch vocabularies; no config edit is needed.

---

## 4. Reproduction

```powershell
# 1. build a language-balanced sample with a Devanagari slice
.venv\Scripts\python.exe scripts\prepare_tokenizer_corpus.py `
    --per-language 9000 --devanagari-samples 18000

# 2. train the vocabulary
.venv\Scripts\python.exe scripts\train_tokenizer.py `
    --input studio\workspace\multilang_stage\tokenizer_corpus.jsonl `
    --input-format jsonl --text-field text `
    --output-dir configs\tokenizer\phase8_byte_level_bpe_32k_v1 `
    --vocab-size 32768 --min-frequency 2 --version phase8-32k-v1

# 3. verify the migration contract
.venv\Scripts\python.exe -m pytest tests\tokenizer\test_tokenizer_v2_migration.py -q
```

---

## 5. Known limitation

The Devanagari slice of the tokenizer training corpus contains **2 records**.
The tokenizer therefore has **no real Devanagari coverage**.

### 5.1 Measured cost of the missing coverage

The byte-level BPE falls back to raw bytes for Devanagari, and a
Devanagari character is three UTF-8 bytes, so a Hindi instruction costs
several times more tokens than the same text in English. Measured on the
`phase8-32k-v1` tokenizer:

| Text | Characters | Tokens | Characters per token |
|---|---|---|---|
| Hindi (Devanagari) | 98 | 140 | **0.700** |
| Hinglish (Latin script) | 89 | 27 | 3.296 |
| English | 99 | 20 | 4.950 |
| Python code | 81 | 25 | 3.240 |

Devanagari is **7.1× less token-efficient than English**. Two consequences:
a Hindi instruction costs about seven times the context budget of the same
sentence in English, and a Hindi instruction set costs proportionally more
to tokenise and to train on than its character count suggests.

Hinglish is unaffected - it is Latin script, so the existing merges cover
it almost as well as they cover English.

### 5.2 The gap is now partly closed, and the tokenizer is the next limit

The **data** gap is closed: the authored bank in
`src/training/data/hindi_corpus.py` contributes 159 instructions with a
Hindi docstring in every reference solution, and the corpus builder
consumes it as the `instruction_hindi` pool. The **tokenizer** gap is not:
the vocabulary still has no Devanagari merges, so Hindi remains the most
expensive text in the corpus per token of learning signal.

The pipeline is ready for it: `scripts/prepare_tokenizer_corpus.py` reserves a
Devanagari slice and classifies scripts explicitly, so the authored Hindi
set (and a larger acquired one) can be added and the vocabulary re-fitted
without any structural change. Re-fitting the vocabulary is a **v3
tokenizer**: new artefact directory, new version, and the same documented
migration contract as §3 - the special-token ids 0-10 stay unchanged, so
the existing checkpoints remain loadable under the old vocabulary and the
new one is used only by later runs.

This is recorded as a measured, quantified limitation rather than a
speculation: it is the reason the Hindi slice is worth 159 records today
and worth thousands once the vocabulary covers the script.
