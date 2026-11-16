# NYXO-CODE Tokenizer Evaluation

**Evaluation status:** Phase 2 CPU evaluation complete on the synthetic fixture  
**Evidence class:** Interface and smoke-test evidence; not production corpus quality

## 1. Methodology

Evaluation is performed by `src.tokenizer.evaluation` and the CLI
`scripts/evaluate_tokenizer.py`. It measures:

- Exact encode/decode round-trip accuracy.
- Unknown-token rate.
- Total, average, and maximum sequence length.
- Characters per token and tokens per character.
- Tokens per word, line, and identifier.
- Encoding and decoding sample throughput.
- Serialized artifact size.
- Category-specific results.

Candidate comparison is performed by `scripts/compare_tokenizers.py`.

All runs are CPU-only, use no network access at evaluation time, and consume
only the project-authored fixture.

## 2. Evaluation fixture

File: `tests/fixtures/tokenizer_samples.jsonl`

| Property | Value |
| --- | --- |
| Records | 28 |
| Approximate size | 4.6 KiB |
| Provenance | Original project-authored synthetic fixture |
| External license review | Not applicable to original fixture |
| Categories | English, Hindi, Hinglish, mixed-script, code, Markdown, data, shell, paths, Unicode, whitespace |
| Network required | No |
| Production training corpus | No |

## 3. Selected artifact results

Artifact:

`configs/tokenizer/phase2_byte_level_bpe_v0_1/`

Configuration: Byte-Level BPE, requested/actual vocabulary 512,
`min_frequency=1`, identity normalization.

| Metric | Result |
| --- | ---: |
| Samples | 28 |
| Total tokens | 1,274 |
| Average sequence length | 45.5 |
| Maximum sequence length | 68 |
| Round-trip accuracy | 1.0000 |
| Unknown-token rate | 0.0000 |
| Tokens per character | 0.5736 |
| Characters per token | 1.7433 |
| Serialized artifact | 23,141 bytes |

### Category results

| Category | Samples | Tokens/character | Round-trip | Unknown rate |
| --- | ---: | ---: | ---: | ---: |
| English | 3 | 0.4483 | 1.0000 | 0.0000 |
| Hindi | 3 | 0.8554 | 1.0000 | 0.0000 |
| Hinglish | 4 | 0.4604 | 1.0000 | 0.0000 |
| Mixed-script | 3 | 0.5185 | 1.0000 | 0.0000 |
| Code | 9 | 0.5944 | 1.0000 | 0.0000 |
| Markdown | 1 | 0.5234 | 1.0000 | 0.0000 |
| Unicode | 1 | 0.7907 | 1.0000 | 0.0000 |
| Whitespace | 1 | 0.5962 | 1.0000 | 0.0000 |

The fixture is too small for throughput values to be useful as a production
benchmark. They are retained to verify that the evaluation path runs and emits
consistent fields.

## 4. Candidate comparison

At requested vocabulary size 512:

| Candidate | Actual vocab | Round-trip | Unknown rate | Overall tokens/character | Code | Hindi | Hinglish |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Byte-Level BPE | 512 | 1.0000 | 0.0000 | 0.5736 | 0.5944 | 0.8554 | 0.4604 |
| Byte-Level BPE + fallback flag | 512 | 1.0000 | 0.0000 | 0.5736 | 0.5944 | 0.8554 | 0.4604 |
| Unigram + Metaspace | 439 | 1.0000 | 0.0000 | 0.4989 | 0.4987 | 0.7108 | 0.4245 |

The Unigram candidate was more compact on the fixture, but the Byte-Level BPE
candidate was more robust on the separate unseen-input probe.

## 5. Unseen-input robustness probe

The probe was not part of candidate training and contained unseen scripts,
emoji with a zero-width joiner, a combining mark, an unusual symbol, and a new
path.

| Candidate | Exact probe reconstructions | Unknown tokens |
| --- | ---: | ---: |
| Byte-Level BPE | 5/5 | 0 |
| Byte-Level BPE + fallback flag | 5/5 | 0 |
| Unigram + Metaspace | 0/5 | 8 |

This is evidence for the selected lossless byte fallback behavior, not a broad
multilingual benchmark.

## 6. Vocabulary-size experiment

Requested values 8,000, 16,000, 24,000, and 32,000 were run against the small
fixture. Actual vocabulary sizes saturated at 1,069 for Byte-Level BPE and 439
for Unigram, with identical fixture metrics across those requested values.

Conclusion: the experiment verifies the evaluation machinery but cannot select a
production vocabulary size. A representative, approved corpus is required.

## 7. Correctness coverage

Automated tests cover:

- Empty input.
- English, Hindi, Hinglish, mixed script, and Unicode.
- Tabs, spaces, newlines, and blank lines.
- Programming symbols, identifiers, paths, URLs, and code blocks.
- Emoji and combining marks.
- Special-token IDs and explicit BOS/EOS wrapping.
- Unseen Unicode with byte-level reconstruction.
- Deterministic training.
- UTF-8 file training.
- Save/load behavior.
- Configuration validation.

## 8. Reproduction commands

From the project root:

```text
.venv/Scripts/python.exe -m pytest tests/tokenizer -q

PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/compare_tokenizers.py \
  --input tests/fixtures/tokenizer_samples.jsonl \
  --output configs/tokenizer/phase2_candidate_results.json \
  --vocab-sizes 256 512

PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/compare_tokenizers.py \
  --input tests/fixtures/tokenizer_samples.jsonl \
  --output configs/tokenizer/phase2_vocab_size_results.json \
  --vocab-sizes 8000 16000 24000 32000

PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/evaluate_tokenizer.py \
  --artifact-dir configs/tokenizer/phase2_byte_level_bpe_v0_1 \
  --input tests/fixtures/tokenizer_samples.jsonl \
  --output configs/tokenizer/phase2_byte_level_bpe_v0_1_evaluation.json
```

The UTF-8 output setting is needed for the current Windows console; it does
not change tokenizer behavior or persistent project environment variables.

## 9. Limitations

- No external or large corpus was used.
- No production-quality multilingual or code fertility claim is made.
- The fixture does not represent the frequency distribution of real repositories.
- Throughput numbers on 28 samples are not deployment benchmarks.
- Final vocabulary size and corpus mixture remain open.
- Visual or multimodal tokenization is only represented by a reserved marker;
  no vision functionality was implemented.
