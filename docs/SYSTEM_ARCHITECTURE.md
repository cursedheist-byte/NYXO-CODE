# NYXO-CODE System Architecture

**Document status:** Proposed architecture for Phase 0 review  
**Implementation status:** Tokenizer, Phase 3 reference model, Phase 4 synthetic data/training pipeline, and Phase 5A 5M technical pilot implemented; multimodal system not implemented  
**Approval status:** Baseline model architecture and multimodal strategy require owner approval

## 1. Architectural goals

The architecture must support a coding-specialized foundation model without
coupling it to a future product shell or autonomous agent. It must be modular
enough to replace a tokenizer, model scale, vision adapter, training strategy,
or serving backend without rewriting unrelated components.

The design optimizes for:

- Requirement and context understanding.
- Coding and repository-level reasoning.
- Evidence-driven revision.
- Visual grounding for software tasks.
- Reproducibility and measurable experiments.
- GPU-memory-aware training and inference.
- Clear authorization boundaries around future actions.

## 2. Proposed component boundaries

```text
                         +----------------------+
                         | User / Product Layer |
                         +----------+-----------+
                                    |
                         text, images, project context
                                    v
                         +----------------------+
                         | Request & Context    |
                         | Orchestration        |
                         +----+------------+----+
                              |            |
                              |            +------------------+
                              |                               |
                              v                               v
                    +-------------------+             +-------------------+
                     | Text Tokenizer    |             | Vision Encoder    |
                     | (Phase 2 module) |             | + Projector       |
                    +---------+---------+             +---------+---------+
                              |                                 |
                              +---------------+-----------------+
                                              v
                                  +---------------------------+
                                  | Coding Foundation Model   |
                                  | causal decoder backbone   |
                                  +-------------+-------------+
                                                |
                        logits / representations / uncertainty signals
                                                v
                                  +---------------------------+
                                  | Generation & Inference   |
                                  | KV cache, sampling,      |
                                  | context and batching     |
                                  +-------------+-------------+
                                                |
                              +-----------------+-----------------+
                              |                                   |
                              v                                   v
                    +---------------------+             +--------------------+
                    | Evaluation Harness  |             | Future Agent Layer |
                    | offline and online  |             | tools + approvals  |
                    +---------------------+             +--------------------+
```

The diagram describes boundaries, not implemented interfaces.

### 2.1 Request and context orchestration

This boundary converts user input into a structured model request. It should
eventually track message roles, authorized project context, images, tool
results, explicit requirements, assumptions, unresolved questions, and output
constraints. It must not silently invent project memory or grant agent
permissions.

The orchestration layer is distinct from the model's learned ability to infer
intent. It supplies structured context and enforces product/session policy;
the model remains responsible for understanding and reasoning about that
context.

### 2.2 Text tokenizer

The project develops and evaluates a project-owned tokenizer from approved
data. It must represent natural language, code, whitespace,
indentation, punctuation, Unicode, multilingual text, and common programming
constructs efficiently. The final algorithm and vocabulary size remain open
until corpus statistics and tokenizer experiments exist.

Candidate investigations include byte-level BPE, Unicode-aware BPE, and other
subword approaches. The choice must be evaluated on code fertility, multilingual
coverage, sequence length, reversibility, training cost, and robustness to
unusual identifiers and file contents.

### 2.3 Vision encoder and projector

The multimodal pathway is provisionally modular:

1. An independently selected or independently implemented vision encoder
   produces visual representations.
2. A trainable projection or resampling module maps those representations into
   the language model's conditioning space.
3. The language model consumes visual tokens or another documented visual
   conditioning representation alongside text tokens.

This modular approach makes it possible to evaluate vision separately, replace
the visual backbone, and compare visual-token insertion with cross-attention.
It is not a decision to use pretrained vision weights; any external weights,
if ever considered, require an explicit provenance, license, and independence
decision. A fully unified architecture remains an alternative for research.

### 2.4 Coding foundation model

The primary candidate is a decoder-only causal Transformer with a dense baseline
first. A provisional baseline configuration family should investigate:

- Learned token embeddings.
- Rotary positional embeddings or a justified alternative.
- Causal self-attention.
- Multi-head attention and grouped-query attention as efficiency variants.
- RMSNorm or a justified normalization alternative.
- Gated feed-forward blocks such as SwiGLU as an experimental candidate.
- Residual connections around attention and feed-forward sublayers.
- A tied or untied language-modeling head, measured rather than assumed.
- Autoregressive next-token prediction.
- KV caching and memory-aware context handling.

These are research defaults for the first architecture study, not an approved
final model specification. Every choice must be recorded with an experiment
configuration and measured against the project's targets.

### 2.5 Inference and generation

The future inference module should own model loading, device placement,
precision policy, KV-cache lifecycle, context limits, batching, sampling,
stopping criteria, streaming, and telemetry. It must expose a stable boundary
to evaluation and product layers so that a faster implementation can replace a
reference implementation without changing benchmark definitions.

### 2.6 Evaluation infrastructure

Evaluation must run models through the same documented inference boundary used
by product experiments whenever possible. It owns task adapters, dataset
versions, prompt templates, tool permissions, scoring, run metadata, result
artifacts, and comparison reports. It must never silently mix contaminated
training data with test data.

### 2.7 Future coding agent

The agent is an application/orchestration layer around the model. It is not a
special model head and does not receive unrestricted authority. Its planned
loop is:

```text
inspect authorized workspace
        -> plan
        -> request/verify permissions
        -> make reversible change
        -> run approved checks
        -> inspect evidence
        -> revise or report
```

Command execution, file access, Git changes, and network access must be
explicitly scoped and logged. The foundation model may propose an action; the
agent policy decides whether that action is permitted.

## 3. Data and training flow

```text
approved sources
      -> provenance manifests
      -> license and privacy checks
      -> corruption and quality filtering
      -> exact/near-duplicate detection
      -> contamination screening
      -> versioned train/validation/test assignments
      -> tokenizer statistics and training shards
      -> reproducible training run
      -> portable checkpoint + metrics + manifest
```

Visual data follows the same flow and adds image rights, resolution/format
checks, OCR/privacy review, image-text alignment checks, and visual benchmark
separation.

## 4. Training flow

```text
configuration + code revision + data manifest + seed
                         |
                         v
                 environment validation
                         |
                         v
                 streamed data batches
                         |
                         v
                 forward / loss / backward
                         |
                         v
              gradient accumulation and update
                         |
                         v
         periodic validation, checkpoint, telemetry
                         |
                         v
        evaluation report and reproducibility bundle
```

Training must be restartable from a checkpoint that includes model state,
optimizer/scheduler state as applicable, random-state metadata, configuration,
data-manifest identity, and code revision identity.

## 5. Dense versus Mixture-of-Experts

### Dense baseline

**Advantages:** simpler implementation, simpler memory accounting, easier
debugging, predictable small-scale experiments, and lower orchestration burden.

**Costs:** every parameter is active for every token, so training and inference
compute grow directly with model size.

### Mixture of Experts

**Advantages:** potentially higher parameter capacity at a bounded active-token
compute budget and a possible path to scaling coding specialization.

**Costs:** routing and load balancing add complexity; memory, checkpointing,
communication, reproducibility, and small-hardware utilization become harder.

**Provisional recommendation:** establish a dense, independently reproducible
baseline before considering MoE. MoE should be introduced only if dense scaling
experiments show a clear quality/efficiency reason and the required hardware
and engineering controls are approved.

## 6. Unified versus modular multimodal design

### Modular vision-language path

The provisional recommendation is a modular vision encoder plus learned
projection into a text decoder. This isolates visual experiments, permits
separate ablations, and fits the project's incremental development philosophy.

### Unified model path

A unified architecture may provide tighter cross-modal integration but requires
more simultaneous data, training, and architecture decisions. It may also make
failure analysis and component replacement harder.

The owner must approve the multimodal path after a small, independently
measured text-only baseline and a visual data/compute feasibility review.

## 7. Interfaces that must remain stable

Future implementation should preserve conceptual interfaces for:

- `Tokenizer.encode/decode` with versioned vocabulary metadata.
- `Model.forward` for training and `Model.generate` through the inference
  boundary.
- Multimodal request encoding with explicit image metadata.
- Dataset manifests and sample provenance.
- Evaluation task adapters and structured result records.
- Agent actions with permission scope, inputs, outputs, and logs.

The Phase 3 reference integration currently uses `DecoderOnlyTransformer` and
the tokenizer-backed generation helpers in `src/model/`. Production inference
boundary names and serving types remain deferred. The interfaces must not leak
product-specific assumptions into the model core.

## 8. Architectural risks

- A tokenizer optimized only for English may waste context on code or Hinglish.
- A text-only baseline can hide visual data and alignment failures.
- A large model may exceed the available memory or daily training window.
- Agent capabilities can create security risk if policy is mixed with generation.
- Benchmark contamination can produce misleading progress.
- A custom implementation may reproduce known research errors without focused
  unit and numerical tests.
- Too many moving parts before a baseline exists can make failures impossible
  to attribute.

## 9. Approval questions

The owner must approve before implementation:

1. The dense decoder-only baseline as the first trainable architecture.
2. The provisional Transformer component candidates listed above.
3. The modular vision-language direction for later work.
4. The progressive scale strategy and the non-guaranteed 2B–3B ambition.
5. The rule that external weights are not a foundation for NYXO-CODE.
6. The future agent's explicit-permission and sandbox boundary.
