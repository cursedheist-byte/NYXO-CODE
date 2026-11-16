# NYXO-CODE Phase 5 Readiness Report

**Phase:** 5 — Text-only Scaling Experiments  
**Scope completed:** planning and feasibility assessment  
**Large-scale training:** not authorized or started  
**Report date:** 2026-11-03

## A. Executive summary

The Phase 3/4 foundation is ready for a measured scaling pilot after the owner
approves representative data, tokenizer vocabulary policy, and compute budget.
The current project contains a verified 495,104-parameter decoder-only reference
model, a 512-token validation tokenizer, and a provenance-enforced restartable
pipeline.

Phase 5 readiness work produced:

- verified current model and environment measurements;
- an analytical 1M–1B parameter configuration ladder;
- architecture alternative analysis without replacing the reference model;
- tokenizer vocabulary experiments on the approved 28-record fixture;
- a coding-specialist data strategy that acquires no data;
- training-objective and evaluation strategies;
- storage and compute budgets with assumptions labeled;
- a reproducible experiment plan and one measured baseline probe.

The 28-record fixture is insufficient for coding-quality, multilingual-quality,
or generalization claims. The scaling decision is therefore **deferred**, not
rejected. No 100M, 300M, 500M, or 1B training was started.

## B. Verified current baseline

| Item | Current value | Evidence type |
| --- | ---: | --- |
| Model parameters | 495,104 | measured from loaded model |
| Layers / heads | 2 / 4 | loaded config |
| Hidden / FFN dimensions | 128 / 512 | loaded config |
| Context length | 256 | loaded config |
| Tokenizer vocabulary | 512 | loaded artifact |
| Tokenizer version | 0.1.0 | loaded artifact |
| Model dtype | FP32 | loaded model |
| PyTorch | 2.11.0+cu128 | environment |
| CUDA runtime in PyTorch | 12.8 | environment |
| GPU | RTX 5070, capability 12.0 | PyTorch |
| GPU total memory | 12,820,480,000 bytes | PyTorch |
| GPU free at measurement | 11,379,146,752 bytes | PyTorch |
| Guest RAM total / available | 25,727,832,064 / 16,425,070,592 bytes | Windows API |
| Disk total / free | 536,055,115,776 / 53,567,524,864 bytes | filesystem |
| Phase 3 reference checkpoint | 1,993,357 bytes | artifact |

The exact machine-readable record is
`configs/model/phase5_readiness_measurements.json`.

## Current training/checkpoint interfaces

- Phase 3 model input is integer token IDs with optional targets and attention
  masks; output is vocabulary logits plus optional cross-entropy loss.
- Phase 4 consumes approved manifests, processed JSONL, immutable split IDs, and
  tokenizer-backed streaming batches.
- Phase 3 model-only checkpoints contain model state and tokenizer/model
  compatibility metadata, with optional optimizer state.
- Phase 4 training checkpoints additionally contain optimizer and scheduler
  state, epoch/batch cursor, global step, token count, RNG state, manifest hash,
  preprocessing version, split identity, and a SHA-256 sidecar.

The Phase 3 reference checkpoint was not modified.

## C. Controlled measurement

The readiness probe used the existing tokenizer and synthetic prompts only. It
did not train a scaling candidate. One measured FP32 baseline CUDA step used a
two-sample padded batch of 52 tokens:

- initialization: `0.0165 s`;
- forward pass: `0.0048 s`;
- one training step: `0.7227 s`;
- loss: `5.7619`;
- peak allocated CUDA memory: `28,204,544` bytes;
- peak reserved CUDA memory: `33,554,432` bytes.

These timings are framework smoke measurements with tiny input and are not a
throughput forecast. The synthetic fixture is too small to compare model
quality, scaling laws, or coding ability.

## D. Candidate ladder conclusion

The analytical ladder uses a planning vocabulary of 32,768 and context 2,048.
The 1M label is not attainable under that vocabulary floor: embeddings and
positions alone exceed 2M parameters. The practical first candidates are 5M
and 10M planning configurations. The 100M candidate is a later conditional
pilot; 300M and above require stronger memory/throughput evidence and are not
current training targets.

Detailed configurations and estimates are in `docs/MODEL_SCALING_STRATEGY.md`
and the machine-readable measurement file. All estimates are analytical and
must be replaced by measured pilot data before scale commitments.

## E. Recommendation

After owner approval of a representative manifest, run a **5M technical pilot**
first, followed by a **10M quality pilot** only if the data and evaluation gates
pass. Use a planning vocabulary/context configuration only after the tokenizer
decision is approved. Do not begin 100M+ work in the current Phase 5 handoff.

## F. Required owner decisions

1. Approve a representative, licensed data acquisition plan.
2. Approve production tokenizer vocabulary experimentation on that corpus.
3. Approve the 5M pilot and its compute/storage budget.
4. Decide whether 2,048 context is justified before tokenizer/model scaling.
5. Approve any later 10M, 25M, or 100M pilot separately from this readiness work.
