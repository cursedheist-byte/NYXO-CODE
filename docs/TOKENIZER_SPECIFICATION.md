# NYXO-CODE Tokenizer Specification

**Specification version:** 0.1.0  
**Phase:** 2  
**Status:** Implemented baseline; final production vocabulary requires owner review

## 1. Scope

This specification defines the tokenizer subsystem boundary for NYXO-CODE. It
does not define the Transformer vocabulary embedding, model context policy,
multimodal fusion, or conversation orchestration implementation.

## 2. Selected baseline

| Property | Specification |
| --- | --- |
| Algorithm | Byte-Level BPE |
| Runtime/library | Hugging Face Tokenizers 0.23.3 |
| Pre-tokenizer | `ByteLevel(add_prefix_space=False, use_regex=True)` |
| Decoder | `ByteLevel()` |
| Normalization | Identity; no Unicode normalization or lowercasing |
| Unknown behavior | ByteLevel's complete byte alphabet; `<unk>` remains reserved |
| Training | Deterministic ordered CPU training through the project interface |
| Fixture artifact vocabulary | 512; validation artifact only, not a final production choice |
| Production vocabulary | Undecided pending approved representative corpus |

The model is trained through the established library rather than reimplementing
a low-level BPE engine. NYXO-CODE owns the configuration, data manifest,
special-token namespace, artifact metadata, evaluation, and public wrapper
interface.

## 3. Input and Unicode behavior

- Input must be a Python `str`.
- Input is encoded as UTF-8 by the ByteLevel backend.
- No normalization is applied.
- Case, punctuation, whitespace, tabs, newlines, combining marks, emoji,
  Devanagari, code symbols, and unusual identifiers are preserved through
  encode/decode when the byte-level backend is used.
- Unsupported input types raise `TypeError`.
- Empty strings are valid inputs.
- Malformed or unusual Unicode must not be silently discarded.

Identity normalization is a deliberate code-safety choice. It prevents a
normalizer from silently changing source code or user requirements. A future
normalization policy requires new round-trip and code-preservation evidence.

## 4. Language and content coverage

The subsystem is tested against:

- English technical instructions and Markdown.
- Hindi Devanagari text.
- Roman Hinglish.
- Hindi/English mixed-script text.
- Python, JavaScript, TypeScript, C++, Rust, Go, SQL, HTML, and CSS examples.
- JSON/YAML, shell commands, paths, URLs, identifiers, and Unicode edge cases.

The fixture is intentionally small and original. Coverage means interface and
preservation behavior are tested; it does not establish production language
quality.

## 5. Special-token namespace

Special tokens are assigned stable IDs in this exact order:

| ID | Token | Phase 2 meaning |
| ---: | --- | --- |
| 0 | `<pad>` | Reserved padding token |
| 1 | `<unk>` | Reserved unknown token; not emitted by the selected byte baseline in tested cases |
| 2 | `<bos>` | Reserved beginning-of-sequence marker |
| 3 | `<eos>` | Reserved end-of-sequence marker |
| 4 | `<system>` | Reserved future system-role marker |
| 5 | `<user>` | Reserved future user-role marker |
| 6 | `<assistant>` | Reserved future assistant-role marker |
| 7 | `<tool>` | Reserved future tool boundary marker |
| 8 | `<code>` | Reserved future code-region marker |
| 9 | `</code>` | Reserved future code-region marker |
| 10 | `<image>` | Reserved future multimodal placeholder |

Phase 2 does not implement the conversation protocol or multimodal fusion. The
namespace is kept small and versioned so future phases can refer to stable IDs.
The wrapper only adds BOS/EOS when `encode(..., add_special_tokens=True)` is
explicitly requested.

## 6. Public Python interface

The public wrapper is `src.tokenizer.NyxoTokenizer`.

Core operations:

```python
tokenizer.encode(text: str, add_special_tokens: bool = False) -> list[int]
tokenizer.decode(ids, skip_special_tokens: bool = True) -> str
tokenizer.token_strings(text: str) -> list[str]
tokenizer.token_id(token: str) -> int | None
tokenizer.special_token_id(token: str) -> int
tokenizer.id_to_token(token_id: int) -> str | None
tokenizer.save_pretrained(output_dir, metadata=None)
NyxoTokenizer.from_pretrained(artifact_dir)
```

Training interfaces are independent of the wrapper:

```python
train_from_texts(texts, config) -> tokenizers.Tokenizer
train_from_files(files, config) -> tokenizers.Tokenizer
```

The future model may consume the returned integer IDs without importing model
or product modules.

## 7. Configuration

`TokenizerConfig` records:

- Algorithm name.
- Requested vocabulary size.
- Minimum merge frequency.
- Unknown token.
- Ordered special-token list.
- ByteLevel prefix-space behavior.
- Normalization policy.
- Tokenizer version.

Unsupported algorithms, invalid vocabulary sizes, duplicate special tokens,
missing unknown tokens, and unsupported normalization settings fail with clear
errors.

## 8. Artifact format

Every saved tokenizer artifact directory contains:

```text
tokenizer.json   # Tokenizers model, pre-tokenizer, decoder, and vocabulary
config.json      # NYXO-CODE TokenizerConfig
metadata.json    # schema, version, provenance, special-token IDs, tooling details
```

The fixture artifact is:

`configs/tokenizer/phase2_byte_level_bpe_v0_1/`

Metadata records the local fixture path, SHA-256 hash, sample count, original
fixture status, algorithm, tokenizer library version, and deterministic input
ordering. The artifact does not contain external data.

## 9. Serialization and versioning

- Artifact schema version is `1`.
- Tokenizer version `0.1.0` identifies this baseline interface/configuration.
- Special-token IDs are validated during save/load.
- A vocabulary or algorithm change requires a new tokenizer version and a new
  artifact directory.
- A changed training manifest or preprocessing policy requires a new metadata
  record even if the algorithm is unchanged.
- Existing artifacts must not be silently overwritten by a different
  configuration.

## 10. Future compatibility

The reserved `<image>` token does not implement image handling. The future
multimodal design may choose visual token insertion, projection, or
cross-attention independently. Any such change must preserve text-tokenizer
versioning and record an explicit architecture decision.

The final production vocabulary size, larger approved corpora, tokenizer
regularization, and model-specific context policy remain future decisions.
