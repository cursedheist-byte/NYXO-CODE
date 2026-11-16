# NYXO-CODE Tokenizer Research

**Phase:** 2 — tokenizer research, design, and implementation  
**Research status:** Candidate comparison complete on the approved synthetic fixture  
**Selected baseline:** Byte-Level BPE with identity normalization  
**Production-corpus status:** No external or large corpus was downloaded or used

## 1. Research scope

The tokenizer must support source code, exact formatting, English, Hindi in
Devanagari, Hinglish, mixed scripts, Unicode edge cases, and future reserved
conversation/multimodal markers. The research therefore weighs:

- Lossless reconstruction.
- Robustness to characters absent from the training sample.
- Code punctuation, indentation, tabs, paths, URLs, and identifiers.
- Hindi and mixed-script coverage.
- Sequence length and vocabulary utilization.
- Training and inference complexity.
- Determinism, debugging, serialization, and future extensibility.

The implementation uses Hugging Face Tokenizers `0.23.3` as an external
algorithm/runtime library. The project owns the configuration, special-token
namespace, training interface, fixture, artifact metadata, and evaluation
protocol. The library is Apache License 2.0 according to its upstream license;
this does not decide NYXO-CODE's own project license.

## 2. Candidate architectures

### 2.1 Byte-Level BPE

Byte-Level BPE starts from a complete 256-byte alphabet and learns frequent
merges. The Tokenizers ByteLevel pre-tokenizer maps bytes to visible symbols,
preserves whitespace markers, and supports arbitrary UTF-8 input without an
unknown token being necessary.

**Strengths**

- Complete byte coverage and strong unseen-character behavior.
- No language-specific pre-tokenizer is required.
- Exact preservation of code punctuation, whitespace, tabs, and newlines.
- Deterministic greedy merge process.
- Good fit for malformed or unusual source text and file paths.
- One implementation can cover all target languages and scripts.

**Costs and limitations**

- Byte-level token strings for non-ASCII text can be difficult for humans to
  inspect.
- A small or code-heavy corpus may leave Hindi and other Unicode text more
  fragmented than a Unicode-aware model.
- The final vocabulary size must balance code merges against multilingual
  coverage.

### 2.2 BPE with byte fallback

Byte fallback adds a byte-level escape route to a subword model. It is useful
when the primary model is Unicode-character-based and the vocabulary does not
contain an input character.

In this implementation's `byte_level_bpe_fallback` research variant, the
ByteLevel pre-tokenizer already supplies a complete byte alphabet. The fallback
flag therefore produced effectively identical results on the fixture. It is
retained as a research mode, not selected as a separate architecture.

### 2.3 Unigram with Metaspace

Unigram selects a likely segmentation from a probabilistic vocabulary rather
than applying only deterministic BPE merges. Metaspace represents whitespace
with a visible marker and reconstructs it during decoding.

**Strengths**

- More language-aware segmentation on the small fixture.
- Fewer tokens per character than Byte-Level BPE in the tested 512-size
  comparison.
- Human-readable Unicode pieces are easier to inspect.
- Supports raw multilingual text without a language-specific pre-tokenizer.

**Costs and limitations**

- The tested configuration produced unknown tokens and failed exact round trips
  on unseen scripts, emoji sequences, combining marks, and a new path probe.
- Robust byte fallback would require a different configuration or runtime
  strategy and must be evaluated separately.
- Probabilistic training/segmentation adds another source of configuration and
  debugging complexity.
- Metaspace and normalization choices can affect code formatting if selected
  carelessly.

### 2.4 Other alternatives

**WordLevel** is rejected for the baseline because it needs a very large
vocabulary and has poor unseen identifier and Unicode behavior.

**WordPiece** is useful for some natural-language systems but its conventional
word-boundary assumptions and continuation markers are less natural for source
code, punctuation-heavy syntax, and arbitrary identifiers.

**SentencePiece-style BPE or Unigram** remains a future comparison option. Its
raw Unicode training, byte fallback, and normalization controls are valuable,
but introducing another runtime is not justified while a CPU-only Byte-Level
BPE baseline is available and testable. The project must not assume that
SentencePiece's default NFKC normalization is safe for exact code preservation.

## 3. Official technical references

- Hugging Face Tokenizers documentation describes ByteLevel as a 256-byte
  pre-tokenizer and describes BPE and Unigram model behavior:  
  <https://huggingface.co/docs/tokenizers/en/components>
- Hugging Face Tokenizers upstream license:  
  <https://github.com/huggingface/tokenizers/blob/main/LICENSE>
- SentencePiece upstream documentation describes BPE, Unigram, raw Unicode
  training, normalization, and byte fallback:  
  <https://github.com/google/sentencepiece/blob/master/README.md>
- SentencePiece training options and normalization controls:  
  <https://google.github.io/sentencepiece/doc/options/>

These references informed the comparison. No external training corpus was
downloaded from them.

## 4. Experimental fixture and method

The fixture is `tests/fixtures/tokenizer_samples.jsonl`:

- 28 project-authored records.
- Approximately 4.6 KiB.
- English, Hindi, Hinglish, mixed-script, code, Markdown, JSON/YAML, shell,
  paths, whitespace, Unicode, and identifier examples.
- No external text, repository, dataset, or generated model output.

Candidate training used the same ordered texts, `min_frequency=1`, and requested
vocabulary sizes of 256 and 512. The larger candidate-size smoke test also
used requests of 8,000, 16,000, 24,000, and 32,000. All measurements are
fixture-only evidence and are not production quality claims.

Metrics include exact round-trip accuracy, unknown-token rate, category-specific
sequence lengths, backend JSON size, and CPU training/encoding/decoding timings.

## 5. Candidate results at requested vocabulary size 512

| Candidate | Actual vocabulary | Round-trip | Unknown rate | Overall tokens/character | Code tokens/character | Hindi tokens/character | Hinglish tokens/character | Backend JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Byte-Level BPE | 512 | 1.0000 | 0.0000 | 0.5736 | 0.5944 | 0.8554 | 0.4604 | 9,558 bytes |
| Byte-Level BPE + fallback flag | 512 | 1.0000 | 0.0000 | 0.5736 | 0.5944 | 0.8554 | 0.4604 | 9,557 bytes |
| Unigram + Metaspace | 439 | 1.0000 | 0.0000 | 0.4989 | 0.4987 | 0.7108 | 0.4245 | 13,436 bytes |

The Unigram candidate produced fewer tokens on this small fixture. That is a
useful research observation, not a claim that it will remain better on a
representative multilingual code corpus.

## 6. Unseen-input probe

Five probes were intentionally evaluated after training on the fixture:

- Unseen scripts: `𐍈 Ж 漢 한`.
- An emoji/zero-width-joiner sequence.
- A combining-mark sequence.
- A symbol absent from the fixture.
- A new path containing unseen characters.

| Candidate | Exact probes | Unknown tokens |
| --- | ---: | ---: |
| Byte-Level BPE | 5/5 | 0 |
| Byte-Level BPE + fallback flag | 5/5 | 0 |
| Unigram + Metaspace | 0/5 | 8 |

This probe directly supports Byte-Level BPE's robustness advantage for a coding
system that must not silently lose unusual user text or source characters. It
is still a five-sample probe and must not be treated as a general benchmark.

## 7. Vocabulary-size smoke experiment

The requested 8K/16K/24K/32K values were run on the same tiny fixture. The
fixture did not contain enough information to fill those vocabularies:

| Candidate | Requested sizes | Observed actual vocabulary | Interpretation |
| --- | --- | ---: | --- |
| Byte-Level BPE | 8K, 16K, 24K, 32K | 1,069 for each | Corpus saturation; no final size evidence |
| Unigram + Metaspace | 8K, 16K, 24K, 32K | 439 for each | Corpus saturation; no final size evidence |

The selected production vocabulary size is therefore **not decided by this
experiment**. The 512-token artifact is a fixture artifact for interface and
test validation only.

## 8. Selected architecture

NYXO-CODE adopts **Byte-Level BPE with identity normalization** as the Phase 2
baseline implementation.

The decision is justified by:

1. Exact reconstruction for all fixture samples and all unseen-input probes.
2. Zero unknown-token behavior on the tested unseen characters.
3. Native preservation of indentation, tabs, newlines, punctuation, URLs,
   paths, operators, and arbitrary UTF-8 bytes.
4. Deterministic, compact, CPU-friendly training and inference through an
   established Apache-2.0 library.
5. A clean interface for future model integration without coupling to a
   Transformer or multimodal protocol.

The selected baseline intentionally accepts a possible token-efficiency cost on
Hindi and other Unicode-rich data. That trade-off must be revisited with an
approved representative corpus before final vocabulary selection.

## 9. Known limitations and follow-up research

- The fixture is too small to select a production vocabulary size.
- No production corpus was used, so code fertility and multilingual efficiency
  remain unverified at scale.
- Byte-level token strings can be visually opaque for non-ASCII text.
- The current baseline is deterministic; subword regularization and BPE
  dropout are deferred until data and model objectives justify them.
- Normalization is identity-only. Any future normalization requires exact
  code-preservation tests and a new decision-log entry.
- The model-facing token budget and context-length implications are not known
  until representative corpus statistics exist.
- The `byte_level_bpe_fallback` mode is not a distinct selected architecture
  because ByteLevel already supplies complete byte coverage.

## 10. Decision requiring handoff review

The Phase 2 implementation is ready for review, but the final production
vocabulary size and any training corpus remain owner-approved decisions. Phase 3
must not begin until the owner accepts the tokenizer specification and the
limits of the synthetic-fixture evidence.
