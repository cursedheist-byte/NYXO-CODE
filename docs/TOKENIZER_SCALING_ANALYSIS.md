# NYXO-CODE Tokenizer Scaling Analysis

## Controlled fixture experiment

`configs/tokenizer/phase5_vocab_size_results.json` trained the existing
Byte-Level BPE baseline on the original 28-record tokenizer fixture with
requested vocabularies 8K, 16K, 24K, and 32K. No artifact replaced the Phase 2
512-token tokenizer.

| Requested vocabulary | Actual vocabulary | Total tokens | Average sequence length | Round-trip | Unknown rate | Training time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 1,069 | 671 | 23.96 | 100% | 0% | 0.221 s |
| 16,384 | 1,069 | 671 | 23.96 | 100% | 0% | 0.209 s |
| 24,576 | 1,069 | 671 | 23.96 | 100% | 0% | 0.216 s |
| 32,768 | 1,069 | 671 | 23.96 | 100% | 0% | 0.215 s |

The fixture cannot create enough merges to distinguish these sizes. The result
is a saturation diagnostic, not evidence that 1,069 is a production choice.

## Recommended corpus experiment

After a representative approved corpus exists, compare 8K/16K/24K/32K using:

- code fertility by language and file type;
- identifier and punctuation fragmentation;
- indentation/newline preservation;
- English, Hindi, Hinglish, Devanagari, Romanized Hindi, and code-switched
  sequence length;
- long-file and repository-context token counts;
- unknown-token rate and exact round-trip rate;
- tokenizer training/serialization cost;
- held-out source and benchmark contamination checks.

## Recommendation

Retain Byte-Level BPE with identity normalization and stable special IDs `0–10`
as the baseline. Do not approve a production vocabulary from the synthetic
fixture. A provisional 16K or 32K candidate may be compared later, but the
decision must come from representative corpus statistics rather than convention.
