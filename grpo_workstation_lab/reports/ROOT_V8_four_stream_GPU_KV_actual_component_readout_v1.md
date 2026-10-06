# Ordered GPU KV accumulation: actual component result

One exact B4/C4/B4 triplet on GPU5 (RTX5090), native allocator,8767 tokens. All16 same-run raw tensor checks and24 saved-original tensor hashes match. Both stream scopes closed and the exact lease retired.

| Case | B mean backward (s) | GPU KV backward (s) | Less backward elapsed | Less FW+BW elapsed | Peak reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| global | 2.709251 | 2.643637 | 2.422% | 2.293% | 3.873047 |
| local | 0.751131 | 0.730085 | 2.802% | 2.713% | 1.851562 |

Source-shape KV D2H arithmetic changes144 copies to2; modeled bytes decrease90.39% globally and48.28% locally. These are not measured link counters. Baseline backward drift is shown in the JSON; the small timing savings are single-triplet observations.

Default remains off. No full-model, optimized32768, update or resume promotion is earned. The result narrows the next performance hypothesis toward attention compute/scheduling rather than merely removing KV copies.

[Machine-readable evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_four_stream_GPU_KV_actual_component_readout_v1.json).
