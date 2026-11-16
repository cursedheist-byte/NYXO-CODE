# Training Resource Estimate

**Date:** 2026-11-05
**Scope:** analytical preflight. No training was run for these estimates; measured
values come from the preserved Phase 5A run where noted.

---

## 1. Verified hardware

| Resource | Value | Source |
| --- | --- | --- |
| GPU | NVIDIA GeForce RTX 5070 | `nvidia-smi` |
| VRAM | 12,227 MiB total (≈11.94 GiB usable) | `nvidia-smi`, PyTorch |
| Driver / CUDA | 581.57 / 12.8, PyTorch 2.11.0+cu128 | verified |
| System RAM | 24.0 GiB | `psutil.virtual_memory()` |
| Free disk at final preflight | 26.14 GiB | `hardware_snapshot()` |

The studio refuses to start training when configured RAM/VRAM stop thresholds
(92% / 94%) are reached.

## 2. Model memory

Phase 5A configuration: 6 layers, 4 heads, hidden 256, FFN 1024, context 256,
vocab 512, tied embeddings, measured **4,935,680 parameters**.

| Component | Size |
| --- | ---: |
| fp32 weights | 19.7 MB |
| fp32 gradients | 19.7 MB |
| AdamW first + second moments | 39.5 MB |
| **Steady-state training state** | **≈79 MB** |
| Full checkpoint with optimiser (measured) | **59.3 MB** |
| Weights-only checkpoint | ≈20 MB |
| Activations, measured batch 16 × 256 tokens | 744 MB allocated / 803 MB reserved peak |

Conclusion: the 12 GiB GPU is not the limiting factor for this model. Batch size
can be increased to 32–64 sequences of 256 tokens (8K–16K tokens per step) with
ample headroom. The binding constraints are wall-clock time and corpus quality.

Embedding cost for larger vocabularies at hidden 256 with tied embeddings:

| Vocabulary | Token embedding parameters | Added over 512 | Model total |
| ---: | ---: | ---: | ---: |
| 512 | 131,072 | — | 4,935,680 (measured) |
| 8,192 | 2,097,152 | +1,966,080 | 6,901,760 |
| 16,384 | 4,194,304 | +4,063,232 | 8,998,912 |
| 24,576 | 6,291,456 | +6,160,384 | 11,096,064 |
| 32,768 | 8,388,608 | +8,257,536 | 13,193,216 |

## 3. Throughput

The preserved Phase 5A run processed 122,133 tokens in 258 s at batch 2 while
checkpointing every step: about **472 tokens/second** end-to-end, which is not a
representative throughput because checkpoint and tiny-batch overhead dominate.

A synthetic preflight benchmark measured forward + backward at sequence 256 with
the actual 4,935,680-parameter model (no optimizer step, no dataset, no
checkpoint; `docs/training_benchmark_vocab512.json`):

| Batch | Tokens/step | Seconds/step | Tokens/s | Peak allocated |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,048 | 0.0537 | 38,123 | 402 MB |
| 16 | 4,096 | 0.0468 | 87,465 | 744 MB |
| 32 | 8,192 | 0.0667 | 122,822 | 1,428 MB |
| 64 | 16,384 | 0.0802 | 204,346 | 2,799 MB |

At batch 16 the measured compute-only cost for one epoch over 26,153,642 train
tokens is about 460 s (7.7 min). Including single-threaded tokenization,
validation over 19,620 samples and checkpoint writes, the preflight estimate is
**10–20 minutes** for one epoch. This is an estimate; the first authorised run
must record actual telemetry.

The hypothetical 8,192-vocab variant (6,901,760 parameters) was also measured for
planning (`docs/training_benchmark_vocab8192.json`): batch 16 — 1.26 GB allocated,
0.0406 s/step, 100,901 tokens/s. It is not part of the proposed run.

Corpus scale: 32,327,742 tokens total, 26,153,642 in train. That is ≈5.3 tokens
per parameter, far below the Chinchilla-style ~20 tokens/parameter reference
(≈98.7M tokens for 4.94M parameters). One epoch is a measured first step, not a
compute-optimal pretraining budget.

## 4. Disk

| Artifact | Estimate |
| --- | ---: |
| Repository clones + extracted samples (60 repositories) | several GB; capped by the 16 GiB processing-storage limit |
| Coding corpus v2 (artifacts, rejections, dedup, split) | 1.5 GB measured directory; largest files `rejection_report.json` ~601 MB and `deduplicated.jsonl` ~443 MB |
| Tokenizer candidates (8K/16K/24K/32K) | tens of MB |
| One training run, rolling 3 checkpoints | ≈180 MB (~59 MB each) |
| Evaluation artifacts | < 50 MB |

Free space at final preflight was 26.14 GiB. The configured minimum reserve is
5 GiB, and the Studio monitor stops a run below it.

## 5. Dataset and tokenizer experiment cost

- Dataset build tokenizes every candidate to enforce the context limit. Measured
  tokenizer speed is roughly 1–2 ms per 500-character chunk in Python, so a
  1.5-million-candidate scan is expected to take tens of minutes, plus
  preprocessing, MinHash candidate generation, deduplication and statistics.
- Tokenizer BPE training with the `tokenizers` library on the sampled research
  corpus is expected to take minutes per vocabulary, not hours. Evaluation of
  four candidates is likewise minutes.
- Neither step uses the GPU.

## 6. Training configuration implications

1. Keep the 4.94M model for the first authorised run. It already fits the GPU
   with a large margin.
2. The project supports FP32 and a linear scheduler only. Do not plan bf16
   autocast or cosine decay without an approved implementation change.
3. The preflight proposes batch 16 with accumulation 2 (effective 32), FP32,
   LR 3e-4, warmup 200 and linear decay (`docs/TRAINING_PREFLIGHT.md`).
4. Measure tokens/second and loss over the first few hundred steps before
   committing to further epochs.
5. Do not increase parameters to "use" the GPU. The limiting factor is data and
   evaluation quality.
6. A larger tokenizer vocabulary raises parameter count and must be approved
   separately; it does not change the memory picture materially at these scales.

## 7. Uncertainties

- The corpus token count is only known after the dataset build; all time
  estimates scale linearly with it.
- The host has suspended unexpectedly during acquisition. Wall-clock completion
  time is therefore uncertain even when compute estimates are accurate.
- Throughput depends on sequence packing. Short samples waste batch capacity; the
  historical run averaged ≈291 tokens per 512-token batch.
