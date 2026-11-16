# NYXO-CODE Phase 4 Checkpoint and Recovery

**Implementation:** `src/training/checkpointing.py`

## Checkpoint contents

Each Phase 4 checkpoint contains:

- Phase 4 schema/type and creation metadata.
- Model state dictionary and exact model configuration.
- Tokenizer version, artifact identity, and vocabulary size.
- Dataset manifest ID/version/hash and preprocessing version.
- Immutable split ID.
- Full training configuration.
- Optimizer state and optional scheduler state.
- Epoch, next batch cursor, global update step, and tokens seen.
- Python, NumPy when available, CPU Torch, and CUDA Torch RNG state.

## Safe writes

The manager writes to a temporary file in the destination directory, flushes
and fsyncs it, atomically replaces a new unique checkpoint path, then writes an
atomic SHA-256 sidecar. Existing checkpoints are not overwritten. A failed
temporary write leaves the previous valid checkpoint untouched. Retention keeps
at least one recent checkpoint and never targets the protected Phase 3
reference checkpoint.

## Validation

Loading verifies the sidecar hash and required payload keys before applying state.
It then rejects model configuration, tokenizer, manifest, preprocessing, split,
or training-configuration mismatches. No incompatible checkpoint is silently
loaded.

## Recovery evidence

The Phase 4 test suite runs an uninterrupted two-epoch synthetic run, interrupts
after two updates, resumes from the saved checkpoint, and compares the final
model tensors. The resumed and uninterrupted states match exactly for the test
configuration.
