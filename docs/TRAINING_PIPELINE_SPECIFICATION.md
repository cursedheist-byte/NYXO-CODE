# NYXO-CODE Phase 4 Training Pipeline Specification

**Implementation:** `src/training/pipeline.py`  
**Model boundary:** existing `src.model.DecoderOnlyTransformer`

## Run inputs

Every run receives:

- an approved `DatasetManifest`,
- a processed JSONL path,
- an immutable `SplitAssignment`,
- the existing `NyxoTokenizer` artifact,
- a loaded Phase 3 `ModelConfig`,
- an explicit `Phase4TrainingConfig`, and
- a run directory.

The model vocabulary is resolved from the actual tokenizer. The Phase 3 model
architecture is not replaced or enlarged.

## Training behavior

- Processed samples are read incrementally.
- Tokenization uses `NyxoTokenizer.encode(..., add_special_tokens=True)`.
- Samples exceeding model context are rejected rather than silently truncated.
- Batches use the existing Phase 3 teacher-forcing path and padding ID.
- AdamW, configurable batch size, gradient accumulation, learning rate,
  weight decay, gradient clipping, and a linear scheduler are supported.
- Scheduler state, optimizer state, update step, epoch cursor, token count, and
  RNG state are checkpointed.
- Validation is streamed after each epoch.
- `max_updates` provides a controlled interruption point for recovery tests.

## Resume contract

Checkpoints store the next epoch/batch cursor. Resume reconstructs the same
model/configuration, optimizer, scheduler, data identity, and tokenizer
identity, restores RNG state, skips already completed batches, and continues
from the saved update boundary. Compatibility mismatches fail explicitly.

## Run artifacts

Each run writes:

```text
run_summary.json
metrics.jsonl
events.jsonl
checkpoint_step_*.pt
checkpoint_step_*.pt.sha256
```

Failed runs retain an error summary and telemetry event. Generated runs are
ignored by normal source control.
