# Production Tokenizer Decision

**Decision:** No production vocabulary is selected in Phase 5B.

## Current evidence

The 512-token Byte-Level BPE artifact remains validation-only and its special
token IDs `0–10` are unchanged. The previous fixture comparison requested
8K/16K/24K/32K vocabularies, but every candidate saturated at **1,069 actual
tokens**, achieved 100% round-trip reconstruction, and showed 0% unknown rate.
That synthetic result cannot distinguish production choices.

## Parameter effect at the Phase 5A shape

With hidden size `H=256` and tied embeddings, token embedding parameters are
`V × H`. Keeping every other Phase 5A component fixed gives:

| Vocabulary | Token embeddings | Fixed-shape total estimate |
| ---: | ---: | ---: |
| 512 | 131,072 | 4,935,680 measured |
| 8K | 2,097,152 | 6,901,760 estimate |
| 16K | 4,194,304 | 8,998,912 estimate |
| 24K | 6,291,456 | 11,096,064 estimate |
| 32K | 8,388,608 | 13,193,216 estimate |

These are analytical fixed-shape estimates, not candidate models. At a fixed
approximately 5M budget, a larger vocabulary would require reducing depth,
hidden size, feed-forward capacity, or another component; that tradeoff must
be measured rather than assumed.

## Required representative-corpus experiment

After owner approval of representative, rights-cleared samples, compare all
four candidates on identical slices: code fertility, identifier fragmentation,
long-sequence length, whitespace/indentation, Unicode, Hindi, Hinglish,
Devanagari, Romanized Hindi, mixed scripts, special-token behavior,
encode/decode round trips, and artifact size. Report by language and task type,
not only aggregate averages. Keep the existing artifact and IDs immutable until
the owner approves a replacement.
