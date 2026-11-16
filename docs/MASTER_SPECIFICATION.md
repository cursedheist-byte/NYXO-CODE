# NYXO-CODE Master Specification

**Document status:** Phase 0 baseline specification  
**Project status:** Phase 5B coding intelligence data foundation complete; data acquisition and training pending approval  
**Last reviewed:** 2026-11-03

## 1. Purpose and identity

NYXO-CODE is an independently developed coding-specialized multimodal large
language model and, later, a software-engineering product built around that
model. It is not being designed as a general-purpose conversational chatbot.
Its primary job is to understand software-related intent, reason about
programs and systems, produce and modify code, interpret relevant visual
references, and support reliable development workflows.

The project must prioritize measurable intelligence and usefulness over raw
parameter count. A smaller model that is better trained, more reliable, and
more efficient is preferable to a larger model that performs worse on the
target work.

## 2. Product mission

NYXO-CODE should eventually help a developer move from an idea or problem to
working software by:

1. Understanding the request and the surrounding project context.
2. Separating explicit requirements from assumptions.
3. Detecting ambiguity, missing constraints, and conflicting requirements.
4. Asking focused clarification questions when they materially affect the
   result.
5. Planning an implementation and explaining relevant tradeoffs.
6. Generating, editing, testing, and debugging multi-file software.
7. Interpreting screenshots, diagrams, UI references, and error images when
   provided.
8. Revising its work using tests, logs, compiler output, and user feedback.
9. Communicating uncertainty instead of inventing facts or results.

## 3. Core intelligence priorities

### 3.1 User and requirement understanding

This is a first-class capability, not merely a user-interface feature. The
model must learn to understand:

- Natural English, Hindi, and Hinglish.
- Informal language, imperfect grammar, spelling mistakes, and incomplete
  sentences.
- Technical descriptions and nontechnical descriptions of software needs.
- The user's likely intent when literal wording is shorthand or indirect.
- Explicit requirements, implied requirements, assumptions, and unresolved
  decisions as separate categories.
- Long-running project context, previously accepted decisions, and constraints
  within an authorized workspace.
- When information already exists in the conversation or project and should
  not be requested again.

The expected behavior for a vague request such as “Mujhe ek Blinkit jaisi
grocery app chahiye lekin apne store ke liye” is to identify the likely product
intent, state the interpretation, surface important missing requirements,
propose a suitable plan, and proceed only when the necessary decisions are
known or explicitly accepted.

Instruction-understanding evaluations must cover ambiguity, multi-step
requests, incomplete requests, context retention, multilingual phrasing, and
the ability to distinguish an assumption from a user-provided fact.

### 3.2 Reasoning and problem solving

The model must be evaluated on whether it can:

- Decompose complex problems into useful subproblems.
- Plan architecture and implementation order.
- Compare alternatives using stated constraints.
- Track dependencies across files, modules, and services.
- Find logical, type, integration, and runtime errors.
- Analyze an unfamiliar repository.
- Plan multi-step changes while preserving existing behavior.
- Inspect its own proposed solution for omissions and contradictions.
- Use test results and other evidence to revise an incorrect approach.
- Represent uncertainty and identify what additional evidence is required.

Reasoning quality is measured by task outcomes, correctness, recovery from
failure, and reproducibility—not by explanation style alone.

### 3.3 Coding intelligence

Coding is the primary specialization. Target capabilities include:

- Code generation and completion.
- Debugging and root-cause analysis.
- Code explanation and documentation.
- Refactoring and API evolution.
- Algorithm and data-structure implementation.
- Frontend, backend, database, and full-stack development.
- Multi-file and repository-level changes.
- Test generation and test-driven repair.
- Performance optimization and profiling-informed changes.
- Security review and safe remediation.
- Game-development workflows.
- Reading unfamiliar languages and build systems.

Initial language priorities, in order, are Python, JavaScript, TypeScript, C,
C++, Java, C#, Rust, Go, SQL, HTML, and CSS. This list guides data and
evaluation priorities; it is not a hard architectural restriction.

### 3.4 Visual intelligence

Visual understanding is a core model capability. The eventual system must
learn to interpret images rather than merely accept an image upload.

Target visual tasks include:

- Website and application screenshot analysis.
- UI component, hierarchy, alignment, spacing, typography, and color
  identification.
- Recognition of navigation bars, menus, cards, forms, buttons, and other
  interface structures.
- Visual-reference-to-technical-requirement conversion.
- Comparison of multiple screenshots.
- Interpretation of terminal and application error screenshots.
- Interpretation of programming and architecture diagrams.
- Screenshot-to-code assistance followed by implementation testing and
  refinement.

The vision pathway, visual-language alignment objective, visual data policy,
and evaluation suite must be designed and measured independently before this
capability is considered complete.

## 4. Model requirements

### 4.1 Independence and implementation

- The foundation model must be implemented by this project and trained from
  random initialization.
- Pretrained model weights must not be used as the foundation or renamed as
  NYXO-CODE.
- External libraries and research implementations may be studied or used for
  general utilities when licenses permit, but the project's model design and
  implementation must be documented independently.
- The tokenizer, training pipeline, inference/generation path, and evaluation
  infrastructure are project-owned components to be developed incrementally.
- No implementation is part of Phase 0.

### 4.2 Architecture investigation

The initial primary candidate is a decoder-only causal Transformer. The design
investigation must cover token embeddings, positional information such as RoPE,
causal self-attention, multi-head or grouped-query attention, feed-forward
networks, RMSNorm or justified alternatives, residual paths, Transformer
blocks, a language-modeling head, autoregressive generation, KV caching,
context management, and efficient inference.

Dense and Mixture-of-Experts alternatives must be compared against compute,
quality, memory, implementation complexity, training stability, and serving
requirements. The first trainable baseline should remain simple enough to
debug and reproduce; a larger or sparse architecture requires evidence.

### 4.3 Scale strategy

The long-term ambition is approximately 2B–3B parameters. This is not an
initial requirement or a success criterion by itself. The project must use
progressive experiments:

1. Tiny architecture and pipeline validation models.
2. Small models for data, tokenizer, training, and evaluation experiments.
3. Intermediate models for coding capability and scaling evidence.
4. A larger model only when measured results and available compute justify it.

Every scale increase requires a cost, memory, throughput, data, and evaluation
review. No document may imply that the final scale is feasible on the known
hardware until it has been demonstrated or externally resourced with approval.

## 5. Training and data requirements

- Training must be reproducible from versioned configurations, manifests,
  source revisions, seeds, and recorded environment details.
- Training must support mixed precision where the verified hardware and
  software stack support it, gradient accumulation, configurable batch sizes,
  checkpoint recovery, efficient data loading, and portable checkpoints.
- Dataset acquisition must wait for a documented license and provenance review.
- Data must be deduplicated, quality-filtered, corruption-checked, and split
  into training and validation data without leakage.
- Personal and sensitive data must be minimized and handled under the data
  policy.
- Benchmark and evaluation data must be protected from training contamination.
- Multilingual programming instructions and visual programming examples must
  be intentionally represented rather than assumed to emerge automatically.

## 6. Evaluation requirements

Evaluation is a project gate. The infrastructure must cover:

### Public coding benchmarks

- HumanEval and HumanEval+.
- MBPP and MBPP+.
- LiveCodeBench.
- SWE-bench Verified.
- Aider Polyglot.

### Custom instruction understanding

- English, Hindi, Hinglish, and code-switched instructions.
- Ambiguous and incomplete requirements.
- Multi-step requests.
- Long-context project constraints.
- Explicit-vs-assumed requirement classification.
- Clarification quality and avoidance of redundant questions.

### Software-engineering tasks

- Multi-file implementation.
- Repository-level modification.
- Bug fixing from tests and logs.
- Test generation.
- Refactoring with regression protection.
- Project completion under stated constraints.

### Visual tasks

- Screenshot analysis.
- UI component identification.
- Screenshot-to-code planning and implementation.
- Error screenshot interpretation.
- Multiple-image comparison.
- Diagram and architecture interpretation.

### Efficiency tasks

- End-to-end latency and time to first token.
- Tokens per second.
- Peak GPU and host memory.
- Context utilization and degradation.
- Concurrent request behavior.
- Checkpoint size and load time.

Public benchmark scores must include exact versions, prompts, sampling
settings, pass criteria, hardware, software versions, number of attempts, and
whether tools or retrieval were permitted. The project must not claim
superiority over established models without a controlled, documented
comparison.

## 7. Future coding-agent requirements

The agent layer is separate from the foundation model. It may eventually read
authorized project directories, inspect files, edit and create files, run
approved commands, execute tests, inspect error logs, iterate on fixes, manage
Git changes, and generate applications.

It must enforce:

- Explicit authorization scopes.
- Sandboxed command and code execution.
- Approval for destructive or sensitive operations.
- No unrestricted filesystem access.
- Clear operation logs.
- Reversible changes where practical.

The agent must not blindly execute dangerous commands or treat generated text
as permission.

## 8. Product and ownership requirements

Potential future surfaces include desktop and web applications, local and
cloud inference, a developer API, project workspaces, image uploads,
conversation history, coding-agent workflows, and model management.

Model weights, datasets, source code, trademarks, and deployment rights require
explicit ownership and release decisions. No weights or intellectual property
may be published or transferred without owner approval. Licensing is currently
undecided.

## 9. Compute constraints

The current planning input is an NVIDIA RTX 5070 cloud GPU with approximately
five hours of daily availability. The exact VRAM, driver, CUDA compatibility,
host RAM, storage, and cloud persistence behavior are not yet verified. The
project must not assume that this resource can competitively train the final
2B–3B model from scratch.

Infrastructure must be GPU-memory-aware and support gradient accumulation,
checkpoint recovery, dataset streaming where appropriate, and portable
artifacts. External GPU rental and multi-GPU training are future options only;
no infrastructure purchase or rental is authorized by this specification.

## 10. Initial technology candidates

The following candidates are recommended for investigation because they fit the
research workflow. They are not installed or irrevocably selected during Phase
0.

| Candidate | Proposed role | Justification and constraint |
| --- | --- | --- |
| Python | Primary research and orchestration language | Strong scientific/ML ecosystem and fast iteration. Performance-critical paths must be measured and optimized rather than assumed to be fast. |
| PyTorch | Tensor, autograd, and GPU runtime | Supports custom model research, numerical experimentation, and NVIDIA acceleration. The exact wheel/build must follow verified Python, driver, and CUDA compatibility. |
| CUDA | NVIDIA GPU acceleration | The owner reports an RTX 5070 resource, so CUDA is the primary accelerator path if the device is verified. Driver/runtime compatibility must be measured; no CUDA availability is assumed. |
| Hugging Face Tokenizers | Tokenizer training and low-level utilities | Mature fast tokenization primitives can support experiments while the NYXO-CODE tokenizer design, vocabulary, and provenance remain project-controlled. |
| Hugging Face Datasets | Dataset loading/streaming utility | Useful for structured loading and streaming, but it does not replace NYXO-CODE manifests, license review, deduplication, or contamination controls. |
| NumPy | CPU reference calculations and preprocessing | Useful for simple, inspectable numerical reference tests and data utilities outside the GPU path. |
| Pytest | Automated test framework | Supports focused unit, numerical, data, and integration tests required by the approval-gated roadmap. |
| TensorBoard | Experiment telemetry and visualization | Useful for training curves and resource telemetry; runs must also emit portable machine-readable records so results are not trapped in a UI. |
| FastAPI | Future inference/developer API boundary | A lightweight Python service candidate for a later product layer; it is not part of the Phase 0 or model-core implementation. |
| Git | Source, configuration, and experiment identity | Required for reproducible code revisions, review, and rollback. The target folder is not yet a Git repository; initialization is a later owner-approved workflow step. |

Alternatives remain possible. For example, a lower-level runtime may be
introduced for production inference after profiling, and a different data
format or experiment tracker may be selected if it improves reproducibility.
Any replacement must preserve the documented interfaces and decision history.

## 11. Phase 0 boundaries

Phase 0 may inspect the local environment, create folders, write documents,
prepare configuration templates, and identify unknowns. It must not:

- Train or pretrain a model.
- Download pretrained weights or large datasets.
- Implement the Transformer, tokenizer, vision encoder, inference engine, or
  coding agent.
- Build a web application.
- Create fake AI functionality.
- Claim benchmark or product performance.
- Spend money or publish/transfer project assets.
- Proceed to Phase 1 implementation without owner approval.

## 12. Definition of success

The project is successful when measured experiments show that NYXO-CODE can
reliably understand developer intent, reason through software problems, solve
coding tasks, use visual references when appropriate, and execute efficiently
within its authorized environment. Completion of training, a large parameter
count, or fluent text generation alone is insufficient.
