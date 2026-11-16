# Phase 5B 5M Baseline Evaluation

**Run:** `configs/evaluation/phase5b_baseline_results.json`  
**Scope:** Eight original synthetic test tasks; harness validation only.

## Reproducibility record

| Field | Recorded value |
| --- | --- |
| Checkpoint | `runs/phase5a_5m/smoke/checkpoint_step_00000006_r1.pt` |
| Checkpoint SHA-256 | `9f5195bbc8d3f928fec62124917aa1e56754c23f698dc3b18deef77c0da85078` |
| Checkpoint size | 59,336,795 bytes |
| Model | 4,935,680 parameters; six layers; 256 hidden; 1,024 FFN |
| Tokenizer | Byte-Level BPE `0.1.0`, vocabulary 512; artifact ID recorded in JSON |
| Decoding | greedy, temperature 0.0, max 16 new tokens, top-k unset |
| Evaluation version | `phase5b-eval-v0.1.0` |
| Dataset/manifest | `phase5b-evaluation-v0.1.0` / `phase5b-evaluation-manifest-v0.1.0` |

## Measured result

- Tasks: **8**
- Automated passes: **0**
- Automated failures: **8**
- Failure categories: **4 `empty_output`**, **4 `expected_content_missing`**
- Generated outputs, prompts, and task IDs are retained in the machine-readable
  result; no output was hidden or corrected.

The model often returned the prompt unchanged or with a minimal continuation
such as `e`; the evaluator scores only text after the prompt. This is an honest
baseline for the current checkpoint, not evidence of coding intelligence and
not a comparison against a representative coding benchmark.
