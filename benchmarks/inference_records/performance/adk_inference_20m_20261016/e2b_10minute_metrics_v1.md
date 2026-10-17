# E2B 32K: retained 600-second measurements

| Metric | Native | Selected Mirage projections |
| --- | ---: | ---: |
| Useful matrix MFU, six-GPU capacity (%) | 0.2465 | 0.1636 |
| Uncached prefill (tokens/s) | 19,168.31 | 16,693.56 |
| Decode, excluding first token (tokens/s) | 179.78 | 179.53 |
| DRAM read, summed six boards (GB/s) | 524.03 | 557.73 |
| DRAM write, summed six boards (GB/s) | 43.95 | 39.75 |
| Mean power, six boards (W) | 498.53 | 510.84 |
| Board energy over 600 s (J) | 299,119 | 306,504 |

Both measurements use the exact first 600 seconds of previously closed 20-minute ADK runs. They use the original E2B BF16 checkpoint, a 32,768-token ceiling and 24,576-token compaction threshold. Native actual context reaches25,430 tokens (median9,309); Mirage reaches24,905 (median8,308.5). These are not fully occupied32K measurements or fresh10-minute actor launches.

MFU uses useful accepted matrix FLOPs divided by600 seconds and the sum of six dense BF16/FP32-accumulate peaks (1,124.1TFLOP/s). Hardware bandwidth is time weighted over that same interval; power/energy cover the six GPU boards. Host power is excluded.

Selected Mirage projections show no decode gain in these observations. The trajectories differ, and serving quality is unqualified, so these rates do not establish a causal speedup. Full persistent-model decoding remains unverified.

[Machine-readable measurements and source hashes](preparation/e2b_10minute_metrics_compact_v1.json).
