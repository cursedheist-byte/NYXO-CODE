# NYXO-CODE Phase 5A Parameter Analysis

## Exact calculation

For vocabulary `V=512`, context `C=256`, layers `L=6`, hidden size `H=256`,
FFN size `F=1024`, bias enabled, and tied output embeddings:

| Component | Calculation | Parameters |
| --- | ---: | ---: |
| Token embeddings | `V × H` | 131,072 |
| Learned positions | `C × H` | 65,536 |
| Q/K/V weights | `L × 3H²` | 1,179,648 |
| Attention output weights | `L × H²` | 393,216 |
| Attention biases | `L × 4H` | 6,144 |
| Feed-forward weights | `L × (H×F + F×H)` | 3,145,728 |
| Feed-forward biases | `L × (F + H)` | 7,680 |
| Decoder block LayerNorm parameters | `L × 4H` | 6,144 |
| Final LayerNorm | `2H` | 512 |
| Untied LM head | tied | 0 |
| **Total** | sum | **4,935,680** |

The loaded PyTorch model reports **4,935,680 total and trainable parameters**.
Non-trainable causal masks are created dynamically and are not counted.

## Storage implications

- FP32 raw parameter storage: approximately 19.74 MB.
- FP16/BF16 raw parameter storage estimate: approximately 9.87 MB.
- Phase 5A optimizer checkpoint measured approximately 59.34 MB because it
  stores model, optimizer, scheduler, RNG, and metadata state.

The actual measured checkpoint size is in
`configs/model/phase5a_pilot_results.json`.
