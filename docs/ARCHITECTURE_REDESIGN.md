# NYXO-CODE — Architecture Redesign

**Date:** 2026-11-16
**Status:** implemented and benchmarked on the target hardware
**Scope:** replacement architecture for the Phase-8 training programme onward.

---

## 1. Why the existing model must be replaced

The Phase-7 model is a pre-2019 baseline that happens to work at 29.7M
parameters. It cannot be scaled, and it cannot be trained efficiently:

| Component | Phase-7 model | Consequence at scale |
|---|---|---|
| Position encoding | learned absolute, 512×512 | context hard-capped at 512; no extrapolation; 262k parameters spent on positions |
| Normalisation | LayerNorm | mean subtraction + bias per norm; 2 norms per block |
| Feed-forward | GELU MLP | 2 matrices; gated GELU is now standard |
| Attention | manual `matmul → mask → softmax` | materialises `[B,H,T,T]`; no fused kernel; quadratic activation wall |
| Heads | single group | no key/value sharing; KV cache cannot be shrunk |
| Precision | fp32 everywhere | tensor cores idle; 4× the memory traffic of bf16 |
| Activation memory | all retained | no gradient checkpointing; long context impossible |
| Batching | fixed batch size | padded batches waste compute |

The decisive constraint is not the model but the **training stack**. The
Phase-7 trainer runs fp32 AdamW with no accumulation, no gradient
checkpointing and no autocast, which fixes the practical ceiling at roughly
64M parameters on this GPU regardless of architecture.

The replacement therefore changes **both** the model and the trainer, while
keeping the tokenizer, the corpus JSONL schema and the evaluation harness
valid so that every existing checkpoint and measurement stays comparable.

---

## 2. Target architecture

```
tokens ─► embedding (tied with lm_head, scaled by √d)
       ─► N × [ RMSNorm → GQA attention (RoPE, QK-norm) → +residual
                RMSNorm → SwiGLU FFN             → +residual ]
       ─► RMSNorm → lm_head → logits
```

| Component | Choice | Why |
|---|---|---|
| Positions | **RoPE** (rotate-half, θ=10000) | relative-position encoding; the same weights can be evaluated at a longer context than they were trained on; no position parameters |
| Normalisation | **RMSNorm** (fp32 reduction) | removes mean subtraction and bias; one reduction instead of two; the fp32 reduction prevents bf16 overflow in the squared activations |
| Feed-forward | **SwiGLU** | gating is consistently better than a plain GELU MLP at equal parameter count |
| Attention | **Grouped-query attention** | key/value heads can be fewer than query heads; shrinks the KV cache and the projection parameters without reducing query diversity |
| Attention kernel | `F.scaled_dot_product_attention` | dispatches to FlashAttention / memory-efficient kernels on sm_120; never materialises the score matrix |
| Attention stability | **QK-norm** (RMSNorm over head dim) | bounds the attention logits; the mechanism that keeps long contexts numerically stable |
| Bias | none on projections | modern default; removes a small parameter and memory cost |
| Residual init | output projections scaled by `1/√(2N)` | keeps the residual-stream variance constant with depth |
| Dropout | 0.0 by default | dropout was a small-model regulariser; at this data scale it only slows convergence |
| Context | 1024 (2048 supported) | 4× the Phase-7 context |

### 2.1 Implementation

| File | Contents |
|---|---|
| `src/model/modern/config.py` | `ModernModelConfig` with analytic parameter breakdown; `swiglu_hidden_dim()` |
| `src/model/modern/norm.py` | `RMSNorm` |
| `src/model/modern/rope.py` | `RotaryEmbedding`, `apply_rotary` |
| `src/model/modern/attention.py` | `GroupedQueryAttention` with SDPA, GQA, QK-norm, padding-mask expansion |
| `src/model/modern/ffn.py` | `SwiGLUFeedForward` |
| `src/model/modern/transformer.py` | `ModernDecoderOnlyTransformer` with gradient checkpointing |
| `src/model/modern/generation.py` | batched greedy / nucleus sampling |
| `src/model/modern/checkpoint.py` | bf16 weight checkpoints with separate optimiser state |
| `src/training/modern/data.py` | token-budget batching, prompt-masked targets |
| `src/training/modern/trainer.py` | bf16 autocast, accumulation, clipping, cosine schedule, resume |

The Phase-7 tree (`src/model/transformer.py` and friends) is **untouched**,
so every existing checkpoint, test and evaluation harness keeps working.

### 2.2 Correctness evidence

`tests/model/test_modern_transformer.py` — 18 tests, all passing:

* the analytic parameter count equals the materialised parameter count;
* untied embeddings add exactly one vocabulary matrix;
* RMSNorm produces unit RMS and preserves the input dtype under autocast;
* RoPE preserves vector norms and rejects an odd head dimension;
* the model rejects over-long sequences and out-of-range token ids;
* the GQA path and the multi-head path both run and produce finite logits;
* **causality**: changing the last token does not change any earlier logit;
* gradient checkpointing produces the same logits as the plain forward;
* configuration round-trips through JSON and validates head divisibility.

The full pre-existing suite (115 tests) also still passes — the new
architecture is additive, not a replacement.

---

## 3. Parameter calculations

For a decoder-only model with tied embeddings, GQA and SwiGLU:

```
attention per layer = d·(H·h) + d·(H_kv·h) + d·(H_kv·h) + (H·h)·d  [+ QK-norm 2h]
feed-forward        = 3·d·f
norms               = 2·N·d + d
embedding           = V·d
total               = V·d + N·(attention + feed-forward) + norms
```

with `h = d/H`, `H_kv = H/G` and `f = ⌈8d/3⌉` rounded up to a multiple of 64.

| Configuration | L | H | H_kv | d | f | **Parameters** |
|---|---|---|---|---|---|---|
| Phase-7 model (for reference) | 8 | 8 | 8 | 512 | 2,048 (GELU) | **29,676,544** |
| Modern 29M equivalent | 8 | 8 | 8 | 512 | 1,408 | 29,894,144 |
| Modern 48M | 10 | 10 | 2 | 640 | 1,792 | 48,265,600 |
| **Modern 132M (GQA)** | 20 | 12 | 4 | 768 | 2,048 | **132,154,624** |
| Modern 148M (MHA) | 20 | 12 | 12 | 768 | 2,048 | 147,883,264 |
| **Modern 274M (GQA)** | 24 | 16 | 4 | 1,024 | 2,816 | **274,255,872** |

GQA saves **10.6 %** of the parameters at the 132M point (132.2M vs 147.9M)
and is 10.8 % faster per step, because the key/value projections shrink from
`d×d` to `d×(d/3)` per layer.

---

## 4. Measured performance on the target hardware

Hardware: RTX 5070, 12,227 MiB VRAM, sm_120; torch 2.11.0+cu128.
Conditions: bf16 autocast, gradient checkpointing on, fused AdamW with fp32
states, 16,384 tokens per micro-step, sequence length 1,024, 8 measured steps
after 2 warm-up steps. Reproduce with
`scripts/benchmark_modern_stack.py --full`; raw output in
`docs/evaluation/modern_stack_benchmark.json`.

| Configuration | Parameters | tokens/s | s/step | Peak allocated | Peak reserved |
|---|---|---|---|---|---|
| Modern 29M equivalent | 29,894,144 | **51,000** | 0.321 | 2,502 MB | 3,052 MB |
| Modern 48M | 48,265,600 | 34,279 | 0.478 | 2,886 MB | 3,348 MB |
| Modern 132M (GQA) | 132,154,624 | **16,909** | 0.969 | 4,434 MB | 5,108 MB |
| Modern 148M (MHA) | 147,883,264 | 15,263 | 1.073 | 4,610 MB | 5,598 MB |
| Modern 274M (GQA) | 274,255,872 | **9,822** | 1.668 | 6,684 MB | 8,068 MB |
| Modern 274M (GQA), ctx 2,048 | 274,255,872 | 8,981 | 1.824 | 6,696 MB | 8,080 MB |

### 4.1 Comparison with the Phase-7 stack

| | Phase-7 stack | Modern stack, same size |
|---|---|---|
| Throughput | ~10,800 tokens/s | **~51,000 tokens/s** |
| Speed-up | — | **4.7×** |
| Peak VRAM | ~6,400 MB reserved | **3,052 MB reserved** |
| Context | 512 | 1,024 (2,048 measured) |

The 4.7× throughput comes from three independent changes: bf16 tensor-core
matmuls, the fused SDPA attention kernel, and token-budget batching that
removes most padding waste.

### 4.3 The vocabulary dominates memory, and chunking alone is not enough

The table in §4 was measured with the **8k vocabulary** (132,154,624
parameters for the 132M configuration). The Phase-8 run uses the **32k
vocabulary**, which adds 18,576 embedding rows and — far more importantly —
multiplies the size of the logit tensor by four.

That tensor is the memory bottleneck. For a 32 × 1,024 batch the logit
matrix is 32,768 rows × 32,768 classes = 2.1 GB in bf16, and
`cross_entropy` wants a float32 copy of it (4.3 GB) plus a float32
log-softmax output (4.3 GB) that it retains for the backward pass.

Measured on the RTX 5070, bf16 autocast, gradient checkpointing on, 32 ×
1,024 tokens, 100 % supervised (`scripts/profile_loss_memory.py`; raw output
in `docs/evaluation/loss_memory_profile_132m.json`):

| Loss variant | Peak allocated | Peak reserved | tokens/s | Loss |
|---|---|---|---|---|
| unchunked | 15,087 MB | **18,188 MB** | 4,232 | 15.065613 |
| chunk 4,096, logits retained | 7,919 MB | 9,746 MB | 18,471 | 15.065614 |
| **chunk 4,096, logits recomputed** | **4,545 MB** | **6,166 MB** | 17,841 | 15.065614 |
| chunk 1,024, logits recomputed | 4,479 MB | 5,370 MB | 17,562 | 15.065615 |

> **The loss column was re-measured on 2026-11-22.** The original profile
> was run with the broken copy-target convention and reported 0.011879 for
> every variant — a number that was an artefact of the bug, not a property
> of the memory layout. The memory columns are unchanged to within a few
> megabytes, which is the point: the conclusions below are about memory,
> and they were and remain correct. The loss is now 15.0656, the correct
> value for an untrained model on a 32,768-token vocabulary, and all four
> variants still agree to six decimals.

Three conclusions, each of which changed the design:

1. **The unchunked path does not fit.** It reserved 18.2 GB on a 12.2 GB
   card; the driver spilled to system memory, which is why it was also the
   slowest variant — more than four times slower than the recomputed
   chunked path. The measured "9,038 MB peak" of the first trainer dry
   run was this same effect at a half-size batch.
2. **Chunking without recomputation does not bound the peak.** `cross_entropy`
   retains its float32 log-softmax output for the backward pass, so a plain
   chunk loop keeps one retained copy per chunk and the sum over the chunks
   is what is resident during the backward pass. The fix is to *recompute*
   the chunk logits during the backward pass (`loss_chunk_recompute`, now the
   default), so only one chunk of logits exists at a time. That is what turns
   7,919 MB into 4,545 MB.
3. **All variants agree numerically** (identical loss to six decimals), and
   the recomputed path also produces identical gradients — asserted by
   `test_recomputed_chunked_loss_matches_the_plain_chunked_loss`.

Batch sweep with the selected configuration (chunk 4,096, recomputed):

| Batch | Total tokens | Peak reserved | tokens/s |
|---|---|---|---|
| 16 | 16,384 | 4,044 MB | 14,010 |
| **32** | **32,768** | **5,658 MB** | **14,390** |
| 48 | 49,152 | 8,204 MB | 12,509 |
| 64 | 65,536 | 9,948 MB | 13,267 |

Throughput peaks at batch 32, so the launch configuration is
`--max-tokens-per-batch 32768 --max-records-per-batch 128`. The remaining
headroom (12,227 MiB card, 5,658 MB reserved) is enough for the fp32 Adam
states (~1.6 GB) that the trainer allocates on top.

> **Consequence for the scaling strategy.** At 2B parameters the 32k-vocabulary
> logit tensor would be 16× larger again, and the chunked+recomputed loss is
> what keeps it bounded. A larger vocabulary is the single most expensive
> choice in this architecture, which is why the 32k vocabulary is a measured
> trade-off (it buys 18.9 % more characters per token and 23 % fewer tokens
> per identifier, at the cost of 25 % of the 132M model's parameters being
> embedding rows) rather than a free win.

### 4.2 The 274M model fits

6,684 MB allocated / 8,068 MB reserved against 12,227 MiB of VRAM, with the
desktop using ~1,115 MiB. **A 274M-parameter model trains on this GPU**, and
there is headroom for a larger micro-batch. Extending the context to 2,048
costs only 8.7 % throughput and 0.2 % memory.

---

## 5. Memory estimates

### 5.1 Training memory per parameter

| Configuration | bytes/param | 132M | 274M | 2.5B |
|---|---|---|---|---|
| fp32 weights + fp32 grads + fp32 Adam (Phase-7 stack) | 16 | 2.1 GB | 4.4 GB | 40 GB |
| bf16 weights + bf16 grads + fp32 Adam (**this stack**) | 16 | 2.1 GB | 4.4 GB | 40 GB |
| bf16 weights + bf16 grads + 8-bit Adam | 6 | 0.8 GB | 1.6 GB | 15 GB |
| bf16 + 8-bit Adam + fp32 master copy | 10 | 1.3 GB | 2.7 GB | 25 GB |

The implementation keeps fp32 Adam states for numerical stability, which is
the 16 bytes/param row. A bf16-state or 8-bit-state optimiser is the
lever that would matter at 2B+; `bitsandbytes` is not installed in this
environment, so the current stack uses fused fp32-state AdamW.

### 5.2 Checkpoint size

| Format | 132M | 274M | 2.5B |
|---|---|---|---|
| Phase-7 format (fp32 weights + fp32 Adam) | 1.6 GB | 3.3 GB | 30 GB |
| **This stack** (bf16 weights + separate fp32 optimiser file) | 0.25 GB + 0.79 GB | 0.52 GB + 1.64 GB | 5.0 GB + 30 GB |

Splitting weights from optimiser state means a checkpoint can be kept for
evaluation while only one resumable optimiser snapshot is retained, which
matters because this machine has 18.2 GB of free disk.

---

## 6. Scaling strategy

### Stage 1 — Modern 132M (recommended first target)

| Property | Value |
|---|---|
| Parameters | 132,154,624 |
| Context | 1,024 |
| Throughput | ~16,900 tokens/s |
| Tokens per 24 h run | ~1.46 B (11 tokens/param — near the Chinchilla ratio) |
| Peak VRAM | 4.4 GB allocated / 5.1 GB reserved |
| Checkpoint | 0.25 GB weights + 0.79 GB optimiser |

### Stage 2 — Modern 274M

| Property | Value |
|---|---|
| Parameters | 274,255,872 |
| Throughput | ~9,800 tokens/s |
| Tokens per 24 h run | ~848 M (3.1 tokens/param — under-trained, needs multiple runs) |
| Peak VRAM | 6.7 GB allocated / 8.1 GB reserved |

### Stage 3 — 500M–1B (requires an 8-bit or bf16-state optimiser)

At 6 bytes/param plus a 1.6 GB activation budget, a 500M model fits in
~4.5 GB and a 1B model in ~7.6 GB of VRAM. Neither is reachable with fp32
Adam states, so this stage needs `bitsandbytes` (8-bit Adam) or a bf16-state
optimiser, plus a tokenised corpus that is streamed rather than
materialised.

### Stage 4 — 2B–3B (out of reach on this machine)

| Requirement | Needed | Available here |
|---|---|---|
| Weights + grads + 8-bit Adam | 15 GB | 11.9 GiB VRAM |
| Same with fp32 Adam | 40 GB | 23.96 GiB RAM |
| One resumable checkpoint | 5 GB + 30 GB optimiser | 18.2 GiB disk |
| Training tokens at 20/param | 50 B (200 GB of text) | 18.2 GiB disk |
| Wall clock at ~5,000 tok/s (offloaded) | 116 days | — |

A 2B–3B run needs an 80 GB-class GPU with ≥ 500 GB of local NVMe, or a
multi-GPU node with NVLink and a distributed optimiser. The pipeline built
here — bf16 autocast, gradient checkpointing, token-budget batching,
sharded bf16 checkpoints, separate optimiser state — is the prerequisite
for that stage, and the component that must change is the optimiser
(ZeRO-3 / FSDP with CPU offload) plus a streaming data path.

**This document does not claim the 2B–3B objective is met.** It states what
is required to meet it and what this hardware can and cannot do.

---

## 7. Migration and backward compatibility

| Property | Policy |
|---|---|
| Phase-7 model | frozen and untouched; all 79 original checkpoints remain loadable |
| Phase-7 tokenizer | unchanged (`phase7-8k-v1`, vocab 8,192); the new architecture resolves its vocabulary from the artifact exactly as before |
| Corpus schema | unchanged; the new corpus emits the same record fields, so `RecordStore` and the evaluation harnesses work unchanged |
| Checkpoints | new format (`nyxo-modern-checkpoint`), stored in a separate directory tree; the Phase-7 loader is not modified |
| Evaluation | the frozen 39-task suite and the 302-task held-out suite are re-run unchanged against new checkpoints, so results are directly comparable to cycle 15 |
| Selection metric | checkpoints are promoted on **functional** scores only; validation loss is recorded but never used for promotion (the Phase-7 audit proved the two diverge) |

---

## 8. What was rejected, and why

| Option | Reason for rejection |
|---|---|
| Keep the Phase-7 architecture and only add data | The fp32, no-checkpointing trainer caps the model at ~64M on this GPU; the model would remain unable to train beyond 512 context |
| Learned absolute positions with a longer table | Still hard-caps context and spends parameters on positions; RoPE is strictly more flexible here |
| LayerNorm instead of RMSNorm | Valid, but slower per token and carries bias terms; no offsetting benefit at this scale |
| Plain multi-head attention (no GQA) | 10.6 % more parameters and 10.8 % slower for the same quality at the 132M point |
| 8-bit Adam | `bitsandbytes` is not installed; adding it is deferred to the 500M+ stage where it becomes necessary |
| Full 2B–3B model on this machine | Infeasible on VRAM, RAM and disk simultaneously; predicting an OOM was explicitly ruled out by the mission |
| Substituting a pretrained third-party model | Forbidden by the project's training-independence principle |
