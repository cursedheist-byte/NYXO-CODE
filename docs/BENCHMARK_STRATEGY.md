# NYXO-CODE Benchmark Strategy

**Document status:** Evaluation plan for Phase 0 review  
**Results status:** No benchmark has been run; no performance claim is made

## 1. Evaluation principle

NYXO-CODE is successful only when controlled measurements show useful software
engineering capability. Training loss, fluent prose, or a completed training
run is not sufficient evidence.

Every result must identify the model revision, tokenizer revision, checkpoint,
data-manifest identity, code revision, prompt/template version, decoding
settings, tools, hardware, software environment, number of attempts, and
scoring implementation.

## 2. Evaluation layers

### Layer A — component and numerical tests

These tests verify implementation correctness before capability claims:

- Tokenizer round trips and special-token behavior.
- Causal-mask correctness and future-token leakage checks.
- Shape, dtype, device, and gradient checks.
- Deterministic generation under fixed seed and settings.
- KV-cache versus uncached generation equivalence.
- Checkpoint save/load equivalence.
- Data split, manifest, and contamination-control tests.
- Vision tensor shape, image metadata, and alignment checks.

### Layer B — controlled capability tests

Small, versioned task sets isolate a capability such as requirement extraction,
clarification quality, code completion, debugging, or screenshot structure
identification. These tests should be easy to inspect and should not be used as
the sole basis for broad claims.

### Layer C — public benchmarks

Public benchmarks provide external reference points when their current terms,
versions, and permitted use are verified. A benchmark adapter must pin the
dataset/task version and preserve the exact evaluation protocol.

### Layer D — realistic engineering workflows

Repository fixtures measure multi-file changes, tests, build systems, bug
repair, refactoring, and iteration from tool output. Agent-enabled results must
be reported separately from model-only results.

## 3. Public coding benchmark candidates

The initial candidate set is:

- **HumanEval** — function-level code generation.
- **HumanEval+** — expanded tests for HumanEval-style tasks.
- **MBPP** — Python programming problems.
- **MBPP+** — expanded tests for MBPP-style tasks.
- **LiveCodeBench** — time-sensitive coding evaluation; version and task
  windows must be recorded carefully.
- **SWE-bench Verified** — repository-level issue resolution under its defined
  environment and verification protocol.
- **Aider Polyglot** — multi-language coding/editing evaluation.

Before acquisition or execution, the project must verify each benchmark's
current license/terms, version, contamination expectations, allowed tools,
network policy, and scoring code. Public availability does not automatically
grant permission for training use.

## 4. Instruction-understanding evaluation

The custom suite must include balanced examples for:

- English, Hindi, Hinglish, and code-switched instructions.
- Spelling mistakes, informal wording, and incomplete messages.
- Explicit versus implied requirements.
- Ambiguous requests where clarification is appropriate.
- Requests where clarification is unnecessary because context already answers
  the question.
- Conflicting constraints.
- Multi-step requirements with ordering dependencies.
- Long conversations containing accepted decisions and obsolete assumptions.
- Technical and nontechnical descriptions of the same intended product.

Suggested metrics include requirement extraction precision/recall, assumption
classification accuracy, clarification necessity accuracy, question
relevance, redundant-question rate, constraint retention, and successful
downstream task completion.

## 5. Software-engineering evaluation

Versioned repository fixtures should cover:

- Implementing a feature across multiple files.
- Fixing a failing test from a stack trace.
- Debugging an integration failure with incomplete logs.
- Adding tests without weakening existing checks.
- Refactoring while preserving public behavior.
- Updating an API and its consumers.
- Database schema and migration changes.
- Frontend behavior and visual regression tasks.
- Performance changes justified by profiling evidence.
- Security findings with safe remediation.

Each fixture must define the starting revision, allowed files and commands,
success tests, hidden tests where appropriate, timeout, network policy, and
cleanup behavior.

## 6. Visual evaluation

The visual suite must measure actual interpretation, not image-upload handling:

- Screenshot region and component identification.
- Layout hierarchy and relationship extraction.
- Typography, spacing, alignment, and color descriptions.
- Screenshot comparison and change detection.
- Terminal/error screenshot diagnosis.
- Architecture and programming diagram interpretation.
- Screenshot-to-code requirement planning.
- Screenshot-to-code implementation followed by visual and functional tests.

Metrics may include structured extraction accuracy, region localization,
relationship accuracy, requirement completeness, implementation test pass rate,
and human-rated visual fidelity using a documented rubric. Automated visual
similarity must not replace functional correctness or structured evaluation.

## 7. Efficiency evaluation

Record at minimum:

- Time to first token.
- End-to-end latency at defined prompt/output lengths.
- Tokens per second during prompt processing and generation.
- Peak GPU and host memory.
- KV-cache growth with context length.
- Context retention and quality degradation.
- Concurrent-request throughput and tail latency.
- Model load time and checkpoint size.
- Image-conditioning latency and memory overhead.

All measurements must state batch size, sequence lengths, precision, hardware,
warm-up policy, and whether compilation/caching was enabled.

## 8. Experimental controls

- Use fixed prompts and version them.
- Separate development, validation, and final test sets.
- Keep test items hidden from training and prompt engineering where practical.
- Run multiple seeds or attempts when sampling is stochastic.
- Report pass@k or equivalent metrics with the exact k and sampling policy.
- Keep tool access, network access, and context size consistent in comparisons.
- Compare against baselines under the same conditions.
- Store raw outputs and scoring logs subject to data and privacy rules.
- Record failures, not only successful examples.

## 9. Result record schema

Every evaluation run should eventually record:

```text
run_id
timestamp
code_revision
model_revision
tokenizer_revision
checkpoint_id
data_manifest_id
benchmark_and_version
prompt_template_version
hardware_and_environment_report_id
decoding_parameters
tool_and_network_permissions
sample_count
attempt_count
metrics
confidence_or_variance_notes
raw_output_location
failure_summary
reviewer_notes
```

## 10. Reporting rules

- Do not report a score without its evaluation conditions.
- Do not compare scores from incompatible protocols.
- Do not claim general intelligence from a narrow benchmark.
- Do not claim superiority without a controlled comparison and a documented
  statistical or variance discussion.
- Mark preliminary, internal, reproduced, and externally comparable results
  separately.
- Preserve negative results and regressions in the experiment history.

## 11. Evaluation milestones

1. Phase 1: component-test and result-schema validation.
2. Phase 3: tiny-model numerical and overfit tests.
3. Phase 4: pipeline integrity, split, and resume tests.
4. Phase 5: internal coding and instruction evaluations.
5. Phase 6: public benchmark adapters and controlled baselines.
6. Phase 7: visual and multimodal evaluations.
7. Phase 8: isolated agent workflow evaluations.
