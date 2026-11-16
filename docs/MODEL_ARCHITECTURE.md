# NYXO-CODE Phase 3 Reference Model Architecture

**Architecture version:** Phase 3 reference implementation  
**Status:** Implemented and tested  
**Model class:** Tiny decoder-only causal Transformer

## 1. Purpose

This model is a correctness and integration reference for NYXO-CODE. It is not
a production coding model and its synthetic training run is not a capability
benchmark.

The implementation is intentionally small enough to inspect, test, initialize,
train, save, reload, and run on the verified RTX 5070 or CPU.

## 2. Configuration

The initial configuration is stored in `configs/model/phase3_reference.json`.
The model resolves its vocabulary size from the loaded Phase 2 tokenizer
artifact at runtime.

| Setting | Value |
| --- | ---: |
| Architecture | Decoder-only |
| Layers | 2 |
| Attention heads | 4 |
| Embedding dimension | 128 |
| Feed-forward dimension | 512 |
| Maximum sequence length | 256 |
| Dropout | 0.1 |
| Normalization | Pre-norm `LayerNorm` |
| Feed-forward activation | GELU |
| Embedding/output weights | Tied |
| Vocabulary size | Loaded from tokenizer: 512 for the validation artifact |
| Parameters | 495,104 |

The 512 vocabulary is not treated as the production tokenizer vocabulary. It is
the actual loaded Phase 2 validation artifact, and the model refuses unresolved
or incompatible vocabulary configurations.

## 3. Data flow

```text
token IDs [batch, sequence]
        |
        v
token embedding + learned position embedding
        |
        v
embedding dropout
        |
        v
pre-norm causal decoder block x 2
        |
        v
final LayerNorm
        |
        v
tied language-model head
        |
        v
logits [batch, sequence, vocabulary]
```

## 4. Embeddings

`TokenPositionEmbeddings` contains:

- A token embedding table sized from the loaded tokenizer vocabulary.
- A learned positional embedding table up to the configured context length.
- Embedding dropout.

The module validates input rank, token-ID range, and sequence length. It does
not normalize or modify token IDs.

## 5. Causal self-attention

Each block uses multi-head self-attention:

1. A single linear layer produces Q, K, and V projections.
2. The embedding dimension is split across four heads.
3. Attention scores use scaled dot products.
4. An explicit upper-triangular causal mask blocks all future positions.
5. An optional padding mask blocks padded key positions.
6. Softmax and attention dropout are applied.
7. Head outputs are concatenated and passed through an output projection.

The implementation uses a readable PyTorch tensor path rather than hiding the
masking behavior inside an opaque wrapper. Tests verify that changing future
tokens does not change earlier-position outputs.

## 6. Decoder block

Each block is pre-normalized:

```text
x = x + causal_attention(LayerNorm(x))
x = x + feed_forward(LayerNorm(x))
```

The feed-forward sublayer is:

```text
Linear(128 -> 512)
GELU
Linear(512 -> 128)
Dropout
```

There is no encoder, cross-attention, recurrence, vision pathway, or MoE
routing in Phase 3.

## 7. Output and loss

The final normalized hidden states are projected to the dynamically resolved
vocabulary. Input and target sequences use teacher forcing:

```text
input_ids = token_ids[:, :-1]
targets   = token_ids[:, 1:]
```

Cross-entropy ignores the tokenizer's `<pad>` ID. The model output object
contains logits and an optional loss tensor.

## 8. Weight initialization and tying

- Linear and embedding weights use a normal distribution with standard
  deviation `0.02`.
- Linear biases are initialized to zero.
- LayerNorm weights are initialized to one and biases to zero.
- The language-model head shares storage with the token embedding table by
  default.
- The model reports total and trainable parameter counts.

## 9. Generation

`src.model.generation` provides:

- Greedy generation when `temperature=0`.
- Temperature sampling.
- Optional top-k filtering.
- EOS stopping through the tokenizer's `<eos>` ID.
- Maximum-new-token limits.
- Prompt-plus-generation context protection.

The implementation raises an explicit error when the requested prompt and
generation length exceed the configured context. It does not silently truncate
the user's prompt.

## 10. Checkpoints

Reference checkpoints contain:

- Model state dictionary.
- Model configuration.
- Tokenizer version.
- A deterministic tokenizer artifact identifier.
- Tokenizer vocabulary size.
- Parameter counts.
- Training step and seed.
- PyTorch version.
- Optional optimizer state.
- Extra training metadata.

Loading validates tokenizer version, tokenizer artifact identity, vocabulary
size, and exact model configuration before applying weights.

## 11. Training implementation

`src.model.training` provides a small AdamW loop with:

- Deterministic seed setup.
- Batch padding and attention masks.
- Teacher-forced next-token loss.
- Gradient clipping.
- Training and validation loss history.
- Final perplexity calculation.

The Phase 3 fixture is original and synthetic. It validates pipeline behavior,
not coding intelligence.

## 12. Deliberate omissions

The reference model does not implement:

- RoPE or RMSNorm.
- KV caching.
- FlashAttention or fused attention kernels.
- Mixed precision policy.
- Distributed training.
- Gradient accumulation.
- Model parallelism.
- Vision or multimodal input.
- Retrieval or tools.
- Production serving.

These are later research decisions and must not be inferred from this tiny
reference implementation.
