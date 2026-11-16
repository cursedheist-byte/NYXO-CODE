# NYXO-CODE Phase 5 Experiment Plan

## Status

This is an approval-gated plan. Only the baseline readiness measurement and
synthetic tokenizer comparisons have been executed. No scaling candidate has
been trained.

## Experiment 0 — readiness baseline

**Executed:** yes.  
**Data:** existing approved synthetic prompts.  
**Model:** Phase 3 reference, 495,104 parameters.  
**Backend:** RTX 5070 CUDA, FP32.  
**Record:** `configs/model/phase5_readiness_measurements.json`.

## Experiment 1 — tokenizer vocabulary comparison

**Executed:** yes.  
**Data:** original 28-record tokenizer fixture.  
**Candidates:** Byte-Level BPE requested 8K/16K/24K/32K.  
**Result:** all saturated at 1,069 actual vocabulary entries, 100% round trip,
0% unknown rate, 671 total tokens.  
**Record:** `configs/tokenizer/phase5_vocab_size_results.json`.

## Experiment 2 — 5M technical pilot

**Approval required before execution:** representative manifest, tokenizer
policy, model config, GPU budget, storage budget, and pilot stopping criteria.

- Keep the Phase 3 architecture or introduce one isolated architecture variant.
- Use the Phase 4 manifest/split/checkpoint pipeline.
- Record tokens, loss, syntax/execution checks, throughput, peak memory, and
  checkpoint recovery.
- Run on approved data only.

## Experiment 3 — 10M quality pilot

Run only if Experiment 2 demonstrates stable recovery, valid data separation,
and measurable movement on coding/instruction validation. Compare against the
5M checkpoint under the same tokenizer, data, and evaluation conditions.

## Stop conditions

Stop for incompatible tokenizer/model metadata, invalid provenance, split
leakage, checkpoint corruption, unexplained loss divergence, memory pressure,
storage exhaustion, or budget overrun. Preserve the failed run and its telemetry.

## Required experiment record

Every future run must include a unique ID, model/tokenizer config, manifest and
split IDs, seed, environment, dates, checkpoint references, evaluation results,
resource measurements, and limitations. Phase 5 does not authorize Phase 6.
