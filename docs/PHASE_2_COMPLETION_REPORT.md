# NYXO-CODE Phase 2 Completion Report

**Project:** NYXO-CODE  
**Phase:** Phase 2 — tokenizer research, design, and implementation  
**Report date:** 2026-11-03  
**Implementation state:** Complete for the approved CPU/synthetic-fixture scope  
**Handoff state:** Awaiting owner review before Phase 3

## 1. Executive summary

Phase 2 established a reproducible Python 3.12 tokenizer environment, compared
Byte-Level BPE, Byte-Level BPE with a fallback flag, and Unigram with Metaspace,
implemented a modular tokenizer subsystem, created a project-authored synthetic
fixture, and ran automated correctness/evaluation checks.

The selected Phase 2 baseline is **Byte-Level BPE with identity normalization**.
It achieved exact reconstruction on all 28 fixture records and all five unseen
input probes, with zero unknown tokens in those probes. Unigram produced fewer
tokens on the tiny fixture but failed the unseen-input probe, so it remains a
future comparison rather than the current baseline.

The resulting 512-token artifact is a validation artifact only. The production
vocabulary size is intentionally undecided because the synthetic fixture cannot
support that decision.

## 2. Environment setup

### Project environment

| Item | Result |
| --- | --- |
| Python executable | `.venv/Scripts/python.exe` |
| Python version | 3.12.10 |
| pip version | 25.0.1 |
| Environment isolation | Project-local `.venv/` |
| Global Python 3.14 modified | No |
| GPU/CUDA used | No; all tokenizer work was CPU-only |
| PyTorch installed | No |
| CUDA Toolkit installed | No |
| Large dataset downloaded | No |
| Pretrained weights downloaded | No |

### Direct dependencies

```text
pytest==9.1.1
tokenizers==0.23.3
```

The complete transitive environment is recorded in
`requirements-phase2.lock.txt`. The dependency source was PyPI wheels. The
Tokenizers library is used externally under its Apache License 2.0; the project
does not vendor or change that library.

## 3. Research and architecture decision

### Selected baseline

- Algorithm: Byte-Level BPE.
- Pre-tokenizer: `ByteLevel(add_prefix_space=False, use_regex=True)`.
- Decoder: `ByteLevel()`.
- Normalization: identity.
- Stable special-token IDs: 0–10.
- Fixture artifact vocabulary: 512.
- Production vocabulary size: undecided.

### Decision evidence

| Candidate | Fixture round-trip | Unseen probes | Unknown tokens in unseen probes | Overall fixture tokens/character |
| --- | ---: | ---: | ---: | ---: |
| Byte-Level BPE | 28/28 | 5/5 | 0 | 0.5736 |
| Byte-Level BPE + fallback flag | 28/28 | 5/5 | 0 | 0.5736 |
| Unigram + Metaspace | 28/28 | 0/5 | 8 | 0.4989 |

Unigram's lower fixture token count is recorded as useful evidence but does not
outweigh the current robustness requirement for lossless handling of arbitrary
developer input.

## 4. Implemented features

- Versioned `TokenizerConfig` with validation.
- Stable special-token namespace.
- Byte-Level BPE and controlled research candidate backends.
- CPU training from text iterators and UTF-8 files.
- JSONL/text training CLI.
- `NyxoTokenizer` encode/decode wrapper.
- Explicit BOS/EOS wrapping.
- Vocabulary inspection.
- Deterministic JSON artifact serialization.
- Configuration and metadata sidecars.
- SHA-256 input provenance records in trained artifacts.
- Correctness, Unicode, code-preservation, determinism, and save/load tests.
- Category-specific and aggregate evaluation metrics.
- Candidate and vocabulary-size experiment scripts.

## 5. Files created or modified

### Tokenizer implementation

- `src/tokenizer/__init__.py`
- `src/tokenizer/config.py`
- `src/tokenizer/evaluation.py`
- `src/tokenizer/serialization.py`
- `src/tokenizer/special_tokens.py`
- `src/tokenizer/tokenizer.py`
- `src/tokenizer/trainer.py`
- `src/tokenizer/vocabulary.py`

### Scripts and configuration

- `scripts/train_tokenizer.py`
- `scripts/evaluate_tokenizer.py`
- `scripts/compare_tokenizers.py`
- `configs/tokenizer/phase2_byte_level_bpe.json`
- `configs/tokenizer/phase2_candidate_results.json`
- `configs/tokenizer/phase2_vocab_size_results.json`
- `configs/tokenizer/phase2_byte_level_bpe_v0_1/`
- `configs/tokenizer/phase2_byte_level_bpe_v0_1_evaluation.json`

### Fixture and tests

- `tests/fixtures/tokenizer_samples.jsonl`
- `tests/tokenizer/test_tokenizer.py`
- `tests/tokenizer/test_evaluation.py`

### Dependency records

- `requirements-phase2.txt`
- `requirements-phase2.lock.txt`

### Documentation

- `docs/TOKENIZER_RESEARCH.md`
- `docs/TOKENIZER_SPECIFICATION.md`
- `docs/TOKENIZER_EVALUATION.md`
- `docs/PHASE_2_COMPLETION_REPORT.md`
- Updated `docs/DECISION_LOG.md`
- Updated `docs/PROJECT_STATUS.md`
- Updated live status metadata in `README.md`,
  `docs/MASTER_SPECIFICATION.md`, `docs/SYSTEM_ARCHITECTURE.md`, and
  `docs/DEVELOPMENT_ROADMAP.md`, and `docs/AI_AGENT_RULES.md`

The Phase 1 audit remains unchanged as a historical snapshot.

## 6. Artifact evaluation results

Artifact: `configs/tokenizer/phase2_byte_level_bpe_v0_1/`

| Metric | Result |
| --- | ---: |
| Fixture records | 28 |
| Actual vocabulary size | 512 |
| Total tokens | 1,274 |
| Average sequence length | 45.5 |
| Maximum sequence length | 68 |
| Round-trip accuracy | 1.0000 |
| Unknown-token rate | 0.0000 |
| Tokens per character | 0.5736 |
| Characters per token | 1.7433 |
| Serialized artifact size | 23,141 bytes |

These measurements are synthetic-fixture evidence only. They are not model
benchmark results or claims about production corpus quality.

## 7. Tests and verification

### Automated tests

Command:

```text
.venv/Scripts/python.exe -m pytest tests/tokenizer -q
```

Result:

```text
14 passed
```

### Syntax verification

Command:

```text
.venv/Scripts/python.exe -m compileall -q src scripts tests
```

Result: **PASS**

### User-like CLI verification

The following completed successfully:

- Candidate comparison at 256 and 512 requested vocabulary sizes.
- Candidate comparison at 8,000, 16,000, 24,000, and 32,000 requested sizes.
- Training the versioned Byte-Level BPE artifact.
- Loading the saved artifact.
- Evaluating all fixture categories.
- Writing the reproducible JSON evaluation record.

## 8. Disk usage

At report time:

| Item | Approximate size |
| --- | ---: |
| `.venv/` | 65 MiB |
| `src/` | 96 KiB |
| `scripts/` | 44 KiB |
| `tests/` | 64 KiB |
| `configs/tokenizer/` | 239 KiB |
| `docs/` | 164 KiB |
| Free project-volume space | Approximately 58 GiB in the latest `df` view |

No large dataset or model artifact was created.

## 9. Outstanding issues and risks

- The final production vocabulary size is not selected.
- The fixture is too small to establish real-world code fertility or
  multilingual efficiency.
- Byte-Level BPE can be less token-efficient for Unicode-rich text until it is
  trained on a representative approved corpus.
- Byte-level token strings are less human-readable for non-ASCII text.
- The `nvidia-smi` executable still reports an NVML initialization error, though
  this did not affect CPU tokenizer work.
- PyTorch CUDA execution remains unverified and was intentionally not installed.
- External corpus licensing, provenance, privacy, and owner approval remain
  required before production tokenizer training.
- The root project license remains undecided.

## 10. Completion criteria assessment

| Criterion | Result |
| --- | --- |
| Clean Python 3.12 environment exists | PASS |
| Dependencies pinned and documented | PASS |
| Tokenizer research documented | PASS |
| Architecture justified | PASS |
| Tokenizer subsystem implemented | PASS |
| English, Hindi, Hinglish, mixed-script, and code tests exist | PASS |
| Special tokens documented and tested | PASS |
| Save/load functionality works | PASS |
| Evaluation scripts run reproducibly | PASS |
| Relevant tests executed | PASS — 14 passed |
| No large external datasets downloaded | PASS |
| No foundation-model implementation started | PASS |
| Completion report created | PASS |
| Final production vocabulary and tokenizer handoff approved by owner | PENDING OWNER REVIEW |

Phase 2 implementation is complete for the authorized scope. Formal phase
handoff remains pending because the synthetic fixture cannot justify a final
production vocabulary and the owner must accept the documented trade-off.

## 11. Phase 3 recommendation

After owner approval:

1. Preserve tokenizer version `0.1.0` as the integration baseline.
2. Keep the 512-token fixture artifact limited to tests; do not use it as a
   production foundation-model vocabulary without a new decision.
3. Begin Phase 3 with a tiny randomly initialized decoder-only reference model.
4. Integrate the tokenizer through the stable `encode`/`decode` boundary.
5. Add PyTorch only after selecting and verifying an approved Python 3.12 CUDA
   environment from the Phase 1 recommendations.
6. Run model/tokenizer interoperability tests before any training experiment.

Phase 3 has not started.
