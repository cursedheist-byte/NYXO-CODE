# NYXO-CODE Phase 4 Data Pipeline Design

**Phase:** 4 — Data Engineering and Restartable Training Pipeline  
**Status:** Implemented for the authorized synthetic-fixture scope  
**Data policy:** No external data acquired

## Objective

Phase 4 establishes a provenance-first, streaming-capable data path around the
existing Phase 2 tokenizer and Phase 3 `DecoderOnlyTransformer`. It does not
change the tokenizer, model architecture, special-token IDs, or parameter
count.

## Components

```text
approved manifest + source JSONL
             |
             v
UTF-8 / JSON / quality validation
             |
             v
versioned processed JSONL with source traceability
             |
             +--> exact and near-duplicate report
             |
             +--> immutable deterministic split assignment
             |
             v
incremental tokenizer-backed batches
             |
             v
Phase 3 model + gradient accumulation
             |
             +--> atomic Phase 4 checkpoint
             +--> JSONL telemetry
             +--> run summary and storage report
```

## Implemented boundaries

- `src/training/data/manifest.py`: source, license, hash, privacy, and approval
  validation.
- `src/training/data/preprocessing.py`: strict UTF-8 JSONL processing with
  code-preserving text handling and quality reports.
- `src/training/data/deduplication.py`: exact hashes and dependency-free
  near-duplicate similarity with code whitespace treatment.
- `src/training/data/splitting.py`: deterministic duplicate-aware and optional
  source-aware train/validation/test assignments.
- `src/training/data/streaming.py`: line-at-a-time processed-sample and token
  batch readers.
- `src/training/pipeline.py`: Phase 3-compatible training with gradient
  accumulation, scheduler state, validation, checkpoint recovery, and failed-run
  records.
- `src/training/checkpointing.py`: atomic unique checkpoints, sidecar hashes,
  compatibility validation, RNG capture, and retention.
- `src/training/telemetry.py`: machine-readable JSONL metrics/events and
  terminal progress without depending on `nvidia-smi`.
- `src/training/storage.py`: non-destructive size and free-space measurements.

## Scope boundary

The checked-in fixture is original synthetic data for pipeline validation only.
No website, repository, private data, pretrained weights, or external dataset was
downloaded. The system is prepared for future approved sources but does not
claim production data quality or coding capability.

## Reproduction

```text
.venv/Scripts/python.exe scripts/prepare_phase4_data.py
.venv/Scripts/python.exe scripts/train_phase4.py --device cpu
.venv/Scripts/python.exe scripts/report_phase4_storage.py
```

The prepared data and run outputs are outside normal source control through the
repository ignore rules.
