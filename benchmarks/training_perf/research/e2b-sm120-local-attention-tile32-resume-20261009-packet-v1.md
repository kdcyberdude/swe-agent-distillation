# Held SM120 local attention decision

The private candidate is prepared for one bounded compile and operation decision on physical GPU1, UUID `GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67`. Dispatch remains off. Its purpose is to remove masked dense local-attention arithmetic on the SM120 family while preserving the learner workload; the useful causal/window FLOP numerator already excludes those pairs and must remain unchanged. This packet makes no speedup, numerical, training-quality or hardware-limit claim.

The existing SM89 local packed implementation is already selected. This candidate concerns the remaining SM120 route. Source is copied privately from official FlashAttention commit `94e22c906678e5483fa0e9e24d8e787bc2c0ed4c`; installed, vendor and selected running implementations are untouched. The acquisition receipt pins all 49 sources (2,566,631 bytes). The final operation preparation pins 72 source/metadata files (3,010,098 bytes).

Only four source files change through six reversible seams: a local D256 tile selection, matching backward warp layouts, and complete forward/backward/postprocess shared-memory checks. Backward uses 32×32 tiles, four warps with 2×2 MMA layouts and one Q/dO stage. Forward must use 64×32: upstream's `(tile_m*2)%128==0` rule rejects 32 query rows. This is an explicit source constraint, not a measured performance conclusion.

| Complete allocation scope | Source-only estimate | Runtime decision |
| --- | ---: | --- |
| Forward main Q/K/V struct | 65,536 B | Guard actual padded/aligned CuTE struct |
| Backward main Q/K/V/dO, P/dS, LSE/dPsum struct | 70,656 B | Guard actual padded/aligned CuTE struct |
| dQ and grouped shared-KV postprocess union | Not evaluated | Guard actual `max(FP32 accumulator layout, BF16 output layout)` |
| Preprocess for this no-learnable-sink path | No shared allocation in source | Original source retained |

Every guarded allocation must be at most 101,376 bytes. Operand-only accounting is insufficient. Actual CuTE layouts, compiler eligibility, registers/spills, ABI compatibility and occupancy remain unknown until the bounded operation runs. A cap failure or compiler error is a useful retained decision; it does not authorize raising the cap or changing the workload.

The fixed contract is eight Q heads and one original shared KV head, D256, scale1, dropout0 and keys `max(0,q−511)≤k≤q`. The worker verifies the complete original BF16 zero/min additive mask and finite represented operands; the original incoming gradient and shared-KV gradients are retained. FlashAttention receives the equivalent causal window `(511,0)` with `pack_gqa=False`. No new FP64 contractions occur: stored higher-precision full-row Y/gQ/shared-gK/shared-gV references are reused byte-for-byte.

This is mixed arithmetic, not an all-FP32 candidate. QK/logits, softmax statistics and MMA accumulators are FP32, but upstream casts P and dScore to BF16 before the AV/gradient MMAs. Outputs are BF16; grouped shared-KV contributions accumulate in FP32 before one BF16 output, changing the native cast/sum order. The latest global-head precision diagnostic does not qualify this local arithmetic. Both candidate and repeat must pass the unchanged 1.5 BF16 ULP plus 1e−6 full-case RMS coordinate allowance, every-row relative RMSE≤0.0045 and exact-zero-row budget0. Repeat byte differences remain a separate diagnostic.

The retained cases are generated local513 and local1025 fixtures, not model captures:

| Evidence | Exact location / hash |
| --- | --- |
| Original runtime | `benchmarks/results/training_perf/gpu_queue/jobs/e2b_query_tiled_attention_operation_resume_20261008_gpu1_v2/worker/tiled-attention-operation.json`, SHA256 `6b795074bdcfdfe2d4930d1e9c245971992591027aaca872da42fd381d70e81a` |
| local513 proof | Same worker directory, `local513.safetensors`, SHA256 `f1e5e1ec0adf49ea9551e9f661bf066281cab75f95b2867ee1b18606cb731888` |
| local1025 proof | Same worker directory, `local1025.safetensors`, SHA256 `ae8c06b0bdaa96f987a12ba3b75e31e68987ea3a7e1feb5e3a3d1788814e65c1` |

The machine-readable preparation includes full shape/dtype/payload hashes for Q/K/V/gY/mask and all four reused references. Preparation read metadata and small sources only; it did not read tensors or import numerical frameworks. Source inverse checks, all held script syntax and the generated original-worker adaptation passed on CPU45 with zero GPU calls. The `sft31_sdpa_fp64_reference_v1.py` rounding helper is explicitly pinned for the independent CPU readout, without invoking its reference contractions.

Root's next admitted action, after checking local leases and ownership, is one diagnostic job: GPU1 only, one CPU/thread, host RAM8GiB, added GPU memory4GiB, allocator3.5GiB, worker110s and queue120s (maximum0.0334 GPU-hours). Cold compilation, mask/domain validation, input/output copies and both complete forward/backward cases are charged to that budget. Persistent FlashAttention artifact reuse is disabled inside the private child; no ambient architecture overrides may conflict. GPU6 remains excluded.

Root should copy `…-preparation-v1.json` to an admitted plan, change only `default_off=false`, `dispatch_allowed=true`, `root_compile_operation_admission=true` and the hold reason, and add its pinned preparation/admission metadata and source closure. The queue manifest must pin that admitted plan and retain the exact command template and envelope in the preparation. Keep all original and private sources frozen through completion. The independent `…-readout-v1.py --run --job <closed-job> --output <fresh-json>` is CPU-only, one core, RAM2GiB and110s; it binds the actual root plan, manifest, archived sources, queue receipt, complete input/reference payloads and strict gates. No automatic promotion follows either completion.

If compilation and both retained strict gates pass, the next decision requires representative actual7–8k local model inputs/incoming gradients and then a matched critical-path performance screen. These generated cases cannot establish full SFT numerical qualification, pilot quality, broader quality, time to equivalent quality, board energy or useful MFU gains. Removing unnecessary traffic may lower raw bandwidth occupancy while improving necessary-work efficiency. PCIe and whole-worker benefits remain conditional on the measured update critical path; a flat dashboard line cannot establish a hardware limit.
