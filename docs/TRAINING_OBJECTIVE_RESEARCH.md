# NYXO-CODE Training Objective Research

## Objective comparison

| Objective | Role | Strength | Main risk | Phase 5 position |
| --- | --- | --- | --- | --- |
| Causal next-token prediction | foundation pretraining | simple, scalable, naturally supports code completion | learns distribution without explicit task correctness | retain as base objective |
| Code completion | code-focused pretraining slice | directly trains syntax, identifiers, and continuation | narrow prompts can reduce instruction coverage | include as a measured mixture slice |
| Instruction-conditioned generation | supervised fine-tuning | maps requirements to responses and code | small/low-quality labels teach style rather than correctness | later SFT after corpus/evals |
| Code explanation | supervised task | improves code understanding and communication | explanations may be fluent but wrong | include only with technical review |
| Error-to-fix | supervised repair | targets debugging and tests | requires reproducible failures and leakage control | high-value later task |
| Requirement-to-implementation | supervised engineering | targets intent and planning | difficult labels and multi-file validation | later task with executable checks |
| Multi-file/repository context | structured supervised task | targets project-level coherence | expensive context and split leakage | later task, not tiny-fixture evidence |
| Preference optimization | alignment after SFT | can improve reliability/style preferences | preference quality and objective complexity | defer until objective/eval baseline exists |

## Recommended sequence

1. Establish causal next-token loss and executable code-completion validation.
2. Add supervised instruction, debugging, explanation, and testing tasks with
   traceable expected outputs.
3. Add repository-context tasks only when source-aware splits and execution
   harnesses are stable.
4. Consider preference optimization only after measurable failures and a
   reviewed preference dataset exist.

## Pretraining versus adaptation

- **Pretraining:** broad licensed code/text mixture from random initialization.
- **Continued pretraining:** domain or language mixture adjustment; requires
  careful forgetting and contamination evaluation.
- **SFT:** labeled instruction/debugging/repository tasks after a base model.
- **Preference optimization:** post-SFT reliability/style improvement.
- **Evaluation-only:** held-out executable tasks never used for training.

The Phase 4 synthetic run tested pipeline mechanics only. It does not justify an
objective-quality claim or suggest that synthetic examples create exceptional
coding intelligence.
