# Large-SFT packed-base input-VJP route — held operation

The next structural prerequisite is **gate-only transient reconstruction of the original BF16 weight, followed by the original dense input-gradient matmul**. A default-off worker is prepared; primary GPU admission and independent review are required. Small SFT and both GRPO recipes are parked. This operation does not remove FSDP parameters or run training.

## Exact operands and contract

[sft31-w4-vjp-actual-gate-inputs-v1.safetensors](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-w4-vjp-actual-gate-inputs-v1.safetensors) already contains real layer4 gate `full1024.gO/gI` fromrank2 and `tail13.gO/gI` fromrank0. The source traces are `sft31_layer_owner_backward_trace_v1_r1/worker/control/rank2.backward.safetensors` call0 and rank0 call1, with exact original keys and payload digests retained in [CPU preparation](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-w4-input-vjp-v1-CPU-preparation.json).

The compact fixture has no full W tensor. [Original rank2 backward metadata](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_layer_owner_backward_trace_v1_r1/worker/control/rank2.backward.json) records the actual control/replayed BF16 W shape21504×5376, contiguous layout, and digest `8d85ce130ff1816fcc3f0e5049a13b3e473fa622d77768f03e1c5fa3c8b10ee4`. Reconstruct this exact W from the immutable checkpoint gate stem. The previously executed GPU decode checked all W bytes against original CPU decompression; this review reads no tensor payload.

The original derivative is `gI = gO.reshape(M,21504).matmul(W[21504,5376])`, BF16 operands with reduced-precision BF16 reduction disabled. The weight boundary is `BF16_RNE(signed_int4 * BF16_group32_scale)` along original K. Native packed forward remains unchanged. A linear input VJP needs original gO and W; this operation requires no substituted X, synthetic incoming gradient or nonlinear replay.

Up-projection incoming/gradient, current update6 values, full-output higher references and a tail13 higher reference remain unjoined. No grouped gate/up or whole-model arithmetic qualification is claimed.

## Reuse successful evidence; preserve failures

[The existing decoder](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_w4_input_vjp_v1.py:7) consumes raw checkpoint I32 row-major packing and BF16 scales. Reuse only `decode_weight`, then call the original Torch matmul. The earlier fused W4 input-VJP matched full1024 native bits but failed the unchanged absolute accuracy budget; [its speed screen](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-w4-input-vjp-speed-only-v1-independent-readout.json) was2.80024× slower. It stays parked.

Complete W bit equality is the representation gate. Full gI replay/regression uses the published1.5 BF16-ULP plus1e-6 RMS coordinate allowance and0.0045 row-RMSE plus1e-6 RMS allowance. Exact gradient hashes remain diagnostics. Reuse `reference64_sample` and its original16 rows/64 columns from [the retained full1024 proof](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/gpu_queue/jobs/sft31_w4_gate_input_vjp_component_gpu2_v2_r1/worker/full1024.proof.safetensors) with the unchanged accuracy helper. Historical native/candidate cancellation failures remain visible; representation and lifecycle success cannot promote numerical accuracy. No new FP64 contraction or relaxed threshold.

## Conditional storage and communication

| Gate operand | Logical bytes |
|---|---:|
|Original raw I32 packed weight|57,802,752|
|Original BF16 group32 scales|7,225,344|
|Raw packed/scales total|65,028,096|
|Transient BF16 W|231,211,008|
|Full1024 incoming / output|44,040,192 /11,010,048|
|Tail13 incoming / output|559,104 /139,776|

These storage counts give a0.28125 compressed/dense ratio, not wire bandwidth or a speedup. Only removing native frozen dense registration and all remaining dense consumers **before FSDP initialization** can eliminate its dense collective payload. Packed caching by itself leaves the current saved-W backward and FSDP communication intact.

The reused decoder needs **raw** checkpoint orientation. The existing native cache holds **Marlin-repacked** weight and permuted scales. Retaining both complete forms would invalidate the15.40GiB cache bound. A prospective single-owner route retains only unique raw q/scales (16,473,784,320 bytes), temporarily builds original layer Marlin layouts from that resident source for forward, and reconstructs one original dense projection for backward. Fit on24/32GB ranks, register/activation/workspace lifetimes and gain remain unknown. No inverse, full-cache allocation or hardware limit is inferred.

CPU44 owns [the separate frozen-owner integration map](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-packed-frozen-owner-integration-resume-20261009-v1.json). Its proposed insertion follows the original410-spec native selector and precedes `fully_shard`/the current initializer. It must preserve modules, q/v LoRA keys/order and objective while explicitly updating native `.weight` consumers, loader/state checks, FLOP hooks, frozen-state serialization and residual nonnative owners. A whole-model source/memory/training gate follows this semantics prerequisite.

## Executable held packet

[The worker](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-packed-base-VJP-route-resume-20261009-v1-operation.py) requires a frozen-design SHA and explicit root admission. It validates observed `inherited_leases((2,))` descriptors before framework imports, pins the three stdlib helper sources, checks Torch git `cf30153c4c131c8164ee7798e5022d810682e2cb`, CUDA13.0/Triton3.7.1 and the actual Torch/NVML UUID and capability. [The fresh GPU2 receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/large-SFT-current-GPU2-capability-resume-20261009-v1.json) identifies RTX4090, capability8.9; it makes no availability claim.

The proposed operation uses one CPU math thread,8GiB host RAM,4GiB total board-used cap and2.5GiB allocator cap on original GPU2 UUID `GPU-ef79a5da-b848-4f9d-0757-fef2c475b445`. A90-second whole-worker clock/watchdog begins before hashes/imports; the root queue120-second process-group timeout supplies the outer hard bound. Runtime guards cover checkpoint decompression and subsequent work. Receipts are bounded to128MiB.

The candidate deletes the control dense GPU W first, reconstructs transient W, checks complete representation, runs original matmul for both real cases, and requires no surviving dense GPU W plus final allocator allocation at the initial baseline. Failed execution records failed cleanup scope. First compile and output-copy time are labeled diagnostic; no performance pair or speedup is claimed.

Source AST/builtin compilation and default-off entrypoint were checked without framework imports, payload reads or GPU calls. Root must archive the frozen source/design/admission, check fresh ownership/leases, and independently review before enqueueing. All original sources are unchanged.

[Machine-readable packet](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-packed-base-VJP-route-resume-20261009-v1.json) contains source hashes, exact retained-gradient joins, reused reference selection, admission fields, limits and next dependencies. Current qualified best remains the comparable baseline; no new useful-MFU or training result is promoted.
