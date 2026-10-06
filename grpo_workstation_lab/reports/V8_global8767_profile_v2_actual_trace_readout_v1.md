# Actual original global8767 CUDA trace

The saved original untimed replay and all B/C/B raw-byte checks passed. The profiled replay is excluded from every speed timer.

- Actual deterministic FP32 efficient backward: 72 launches, each grid `[1,4,1]`, block `[128,1,1]`, on stream7. Total `9.289451s`; median `137.034ms`, range28.147–228.076ms.
- Original backward CPU phase: `9.829526s`; these backward kernels account for `94.51%` of its wall span. Recorded GPU activity union `9.531160s`; remaining `0.298367s` has no recorded kernel/copy. This is timeline coverage, not an SM utilization measurement.
- Whole replay GPU copies total149.029ms. Host `cudaMemcpyAsync` duration totals9.569s and includes waiting for prior GPU work; it is not a9.569s transfer-bandwidth cost.
- Original initial forward uses32-query grids `[32,8,1]` and tail `[18,8,1]`; backward recompute uses `[32,4,1]` and tail `[18,4,1]`. The backward remains four CTAs for both source-bound query lengths.
- Unprofiled baseline backward9.8573s before/9.8476s after; accumulator candidate9.6510s. This existing accumulator change does not halve elapsed time.

The long, independent four-CTA backward calls support testing two stable streams with the original whole inner calls and serial original-order CPU drains. Actual overlap, memory bounds and exact bytes still require the separate component. The trace's0% occupancy estimate is inconsistent with actual kernel execution; no hardware counter occupancy claim or project speed claim is made.

Metadata/source pins and calculation details are in `V8_global8767_profile_v2_actual_trace_readout_v1.json` (SHA256 `5ed438f2776d2193212d95c2462f0a73d6c81766f9bba58eecec37ede7b93322`). GPU/runtime actions by this analysis:0.
