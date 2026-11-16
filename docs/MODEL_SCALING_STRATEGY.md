# NYXO-CODE Model Scaling Strategy

## Analytical assumptions

The table below assumes the current dense decoder-only structure, tied token and
output embeddings, bias enabled, FFN width 4× hidden width, FP32/FP16 weight
sizes, and a planning vocabulary of 32,768 with 2,048 learned-position context.
The reference implementation currently supports learned positions and FP32;
these are planning estimates rather than implemented production configurations.

Training-memory estimates use 16 bytes/parameter for weights, gradients, and
Adam-style state, plus a heuristic activation term:
`layers × context × hidden × 12 × 2 bytes`. This is not a hardware benchmark.

## Candidate configurations

| Target label | Layers | Heads | Hidden | FFN | Planning params | FP32 weights | FP16/BF16 weights | Estimated training state | Assessment |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1M | 1 | 1 | 64 | 256 | 2.28M | 9.1 MB | 4.6 MB | 39.6 MB | vocabulary floor exceeds target |
| 5M | 2 | 2 | 128 | 512 | 4.85M | 19.4 MB | 9.7 MB | 90.3 MB | measured pilot candidate |
| 10M | 2 | 4 | 256 | 1,024 | 10.49M | 42.0 MB | 21.0 MB | 193.1 MB | first meaningful quality candidate |
| 25M | 6 | 6 | 384 | 1,536 | 24.02M | 96.1 MB | 48.1 MB | 497.7 MB | pilot after 10M evidence |
| 50M | 8 | 8 | 512 | 2,048 | 43.05M | 172.2 MB | 86.1 MB | 890.3 MB | feasible estimate; throughput required |
| 100M | 24 | 8 | 512 | 2,048 | 93.53M | 374.1 MB | 187.1 MB | 2.10 GB | conditional; data/throughput gate |
| 300M | 36 | 12 | 768 | 3,072 | 282.01M | 1.13 GB | 564.0 MB | 5.87 GB | conditional with low batch/context margin |
| 500M | 48 | 14 | 896 | 3,584 | 494.35M | 1.98 GB | 988.7 MB | 10.02 GB | high-risk on 12 GB GPU |
| 1B | 48 | 20 | 1,280 | 5,120 | 989.33M | 3.96 GB | 1.98 GB | 18.85 GB | not feasible under estimate |

The 1M/5M/10M labels are approximate targets, not exact parameter promises.
Actual counts differ because vocabulary and context embeddings are included.

## Scaling gates

1. **Data gate:** source rights, provenance, privacy, and representative coding
   coverage approved.
2. **Tokenizer gate:** vocabulary selected from corpus measurements; stable IDs
   remain `0–10`.
3. **Systems gate:** measured batch size, sequence length, precision, throughput,
   peak memory, and checkpoint recovery.
4. **Quality gate:** executable coding and instruction evaluations show useful
   movement over the previous scale.
5. **Cost gate:** storage and compute fit the approved budget.

## Recommendation

Use 5M as the first technical pilot because it has low estimated memory and can
exercise the full Phase 4 pipeline. Use 10M as the first quality-oriented pilot
after representative data exists. Defer 25M+ until measured quality and
throughput justify it. Do not infer capability from parameter count or training
loss alone.
