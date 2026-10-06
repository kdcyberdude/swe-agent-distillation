# Q0PREFIXLAYER independent outcome review

**Result: completed six-rank, no-update diagnostic; first saved shared-prefix divergence is in layer-0 MLP output on the 5090s and layer-0 attention output on the 4090s. The real optimizer gate remains closed.** `experiments/Q0PREFIXLAYER/heartbeat.json` is inactive, `orchestration/state.json` records `Result=success` and end at 18:01:45 UTC, and all six exclusive `rank_*.json` files contain 68 ordered finite stages. `unit.log` shows six intended preload PCI/UUID receipts, with no recorded traceback. This is a successful diagnostic run, not a numerical parity pass.

## Controlled inputs and stage results

`launch.json` records the six-GPU torchrun under a 1,800-second unit, 160 GiB `MemoryMax`, zero swap and no restart. Its eight source snapshot digests rehash exactly against `code_snapshot/` (CPU SHA256 check, 8/8); these are prelaunch file bytes, not a cryptographic proof of resident tensors. The executed code rechecks the two frozen Q0S2 file hashes, exact shared 1,332-token prefix, local packed QAT source, rank-32/alpha-64 zero adapter, SDPA with math kernel requested, then runs serial 1,332/2,048-token no-grad forwards (`code_snapshot/grpo_workstation_lab/adapters/qat_prefix_layer_trace.py:169-226`). The manifest retains Q0PREFIXMATH's model, IDs, six UUIDs, backend and no-update semantics; it adds BF16 hooks/host copies. Each rank reports the expected physical GPU UUID (`experiments/Q0PREFIXLAYER/rank_0.json` through `rank_5.json`).

| Saved stage | 5090 ranks 0/1/5: max / mean absolute BF16 hidden difference | 4090 ranks 2/3/4: max / mean |
| --- | ---: | ---: |
| Embedding and layer-0 input norm | 0 / 0 | 0 / 0 |
| Layer-0 attention | 0 / 0 | 0.5 / 0.007144 |
| Layer-0 MLP | 0.25 / 0.000420 | 0.5 / 0.002313 |
| Layer-0 output | 0.25 / 0.000055 | 0.5 / 0.000515 |
| Layer-59 output | 5.546875 / 0.002878 | 3.949219 / 0.002969 |
| Final norm | 42.5 / 0.137435 | 50 / 0.142265 |

Values are from `rank_0.json` and `rank_2.json`; all 68 stage summaries and sampled masks are bit-for-bit equal among ranks of the same GPU type. The first nonzero saved stage occurs at shared position **0** on both types. On the 5090s, attention and the post-attention/pre-feedforward norm outputs are BF16-identical across lengths; the MLP output first differs. On the 4090s, attention output already differs. Across the 68 saved stages, 63 are nonzero on 5090 and 66 on 4090. This explains where the saved BF16 trajectories separate; it does not identify the exact GEMM, attention operation, or CUDA kernel that caused them. Sub-BF16 differences can be hidden by output rounding before the first saved unequal stage.

At layer 0, the short and extended actual bool masks have shapes `[1,1,1332,1332]` and `[1,1,2048,2048]`. At sampled query positions 694, 938 and 944, position IDs match the query index; both lengths allow keys `0..query`, counts 695/939/945, with **zero future allowed keys** on every rank (`rank_*.json`, `layer_0_mask_and_position_samples`). This argues against a simple mask-row leak at those positions. Only three rows of layer 0 were captured; it does not prove the whole mask, later full-attention masks, shared-KV values or position-0 mask. The position-0 divergence precedes the 1,024 sliding boundary. Q0PREFIXMATH's selected-score shift remained ~0.10 nat mean under math SDPA (`reports/q0prefixmath_outcome_review.md`); this trace adds localization but no repair.

## Resource audit and limits

`telemetry.jsonl` has 91 samples from 17:53:36 to 18:01:15 UTC. Peak sampled GPU memory used was **20,480 MiB** on 5090s 0/1, **20,171 MiB** on 4090s 2/3/4, and **22,293 MiB** on 5090 GPU 5. Per-rank peak CUDA reserved was 19.066 GiB (5090 0/1), 19.035 GiB (4090s), and 20.666 GiB (5090 5). Sampled cgroup memory peaked at 17.14 GiB, cgroup swap stayed zero, minimum host available was 204.65 GiB, and minimum disk free was 692.89 GiB. GPU 5's sampled used memory is **21.77 GiB**, about 0.27 GiB above the manifest's 21.5-GiB per-GPU peak estimate, though below peak-plus-2-GiB admission allowance; update future estimates from this observation. `ru_maxrss` around 20.5 GiB/rank reflects per-process mapped/shared memory and should not be summed as independent cgroup consumption. Samples can miss transients; no OOM or pressure failure appears in saved evidence.

The results compare learner forwards only, with eight archived Q0S2 generated tokens unused in this trace. They do not establish serving parity, nonzero-adapter parity, suffix invariance at trained actions, backward correctness, GRPO learning, or the 65,536-token target. A next probe should inspect the exact action positions and, if layer-level localization is still needed, capture targeted layer-0 q/k/v and MLP intermediates under a controlled single factor. Do not infer causal leakage or numerical safety solely from the first BF16-unequal hook.
