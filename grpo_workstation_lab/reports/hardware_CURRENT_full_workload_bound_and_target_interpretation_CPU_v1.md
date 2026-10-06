# Full CURRENT constraints and matched hardware targets

Scope: genuine P4/group 5, 140 real calls/144 scheduled calls, 48,238 actions, maximum 8,534 combined tokens, three RTX 5090 and three RTX 4090 GPUs. This is a CPU interpretation of sealed metadata, with no new runtime or tensor reads.

## What the measurements support

The [closed weighted calibration](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_hardware_calibration_six_weighted_actual_CPU_readout_v1.json) measured the rates below. Its hardware, COMMON and contiguous RHS layouts match the older reference. Assigned quantities, block duration and reuse exposure changed; the comparison does not isolate a causal scheduling gain or measure training speed.

| Operation (M × K × N) | Attained reference | 90% matched target |
| --- | ---: | ---: |
| BF16 GEMM 8192 × 8192 × 8192 | 1158.357 TFLOP/s | 1042.521 TFLOP/s |
| BF16 GEMM 1024 × 21504 × 5376 | 1039.400 TFLOP/s | 935.460 TFLOP/s |
| BF16 GEMM 1024 × 5376 × 21504 | 1139.697 TFLOP/s | 1025.727 TFLOP/s |
| device_copy | 5288.466 logical GB/s | 4759.619 logical GB/s |
| pinned_H2D | 126.598 payload GB/s | 113.939 payload GB/s |
| pinned_D2H | 108.084 payload GB/s | 97.276 payload GB/s |

For **identical work**, the target is `rate ≥ 0.9 × reference_rate`, or `duration ≤ reference_duration / 0.9`. Match card, shape/layout, datatype/accumulation, determinism, warmup, reuse, concurrency and assignment. Aggregate rates use actual summed work divided by the common covering interval; per-card CUDA-event rates are separate. One weighted GEMM block gives no repeat-series confidence interval. These are empirical engineering targets, **not 90% of an absolute physical maximum**, and no full-model target attainment is established.

## Necessary full-workload constraints

A fixed execution must satisfy the largest applicable resource and dependency constraint:

- **Arithmetic:** `max_rank,max_engine F_compulsory / P_valid_upper`. Precision, replay and reuse must be counted. With fixed heterogeneous assignments, total FLOPs divided by the sum of card rates hides the slowest rank.
- **Bandwidth/cuts:** `max_resource V_compulsory / B_valid_upper`, covering device memory, directional PCIe ports, shared upstream links and host memory. Full-duplex directions take a maximum unless actual serialization or a shared cut imposes a stronger bound.
- **Collectives:** required remote information divided by cut capacity, plus latency along genuinely dependent collective calls. Default source padding/traversals are profile-specific; a 67 MB synthetic NCCL rate is neither a physical upper roof nor an actual model-operation rate.
- **DAG:** the longest path of minimum node durations, including producer/event waits, bounded live queues, FIFO CPU additions, Step/export/backing release and original fresh restore. `sum_round max_rank` applies when real barriers serialize completed rounds; 24 scheduled rounds alone do not prove every barrier.
- **Ordered phases:** admission/build, update, export/release, original fresh and closure must be charged where they cannot overlap. Their observed durations are not irreducible minima.

The [source ledger](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_source_operation_counts_v1.json) counts 118.557 PFLOPs of direct BF16 matrix work excluding decoder nested replay; a physical-projection reuse model gives 84.345 PFLOPs. It also counts 17.429 TB ideal current-cache H2D and 3.969 TB original attention D2H. These depend on the executed cache/replay policy. The 9.443 TB CPU KV read/write count is logical cache traffic, not a measured DRAM lower bound.

Saved conditional models give 117.553 s BF16 round maxima, 83.652 s with projection reuse, 104.538 s ideal H2D link work and 28.663 s attention D2H link work. Firmware-clock/source/encoded-port assumptions apply; these terms are not independently additive and do not certify a whole-cycle floor. The [collective port model](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_speed_ceiling_compulsory_communication_CPU_v1.json) gives 0.117312 s LoRA ingress, or 0.175968 s with balanced-ring reduction volume, under its fixed 48 gather/24 reduction traversals and Gen4 × 16 coding assumptions. Host/upstream cuts, staging and additional collectives remain unknown.

## Why there is no certified absolute floor

Actual nested checkpoint replay, native padding/dequant/repack, cache misses, activation offload/strides, physical memory traffic, CPU additions, NCCL algorithms and dependency overlap are unresolved. FP32 D512 efficient attention uses FastF32 arithmetic and cannot be priced with a BF16 GEMM rate. The [pinned deterministic-grid explanation](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_attention_deterministic_grid_first_principles_source_explanation_v1.json) supports 4 CTAs per original batch 1/head 4 inner call; eight independent streams expose at most 32 such CTAs, without proving 32 concurrent CTAs or whole-model occupancy.

The [qualified four-stream cycle](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json) took 2,918.557 s, 64.58% less than 8,240.729 s BASE. Its 959.995 s complete-minus-max-backward residual is not an irreducible serial floor. **Full-cycle `T_min`, guaranteed next elapsed and demonstrated model proximity to a universal ceiling remain unknown.**

The useful next evidence is the already running exact eight/async full-cycle, original fresh restore and closed reader, compared with the saved BASE/four-stream costs. That establishes engineering progress. A further near-reference claim needs one declared matched operation/DAG target and corresponding actual source-bound timing/count evidence; no new calibration repetition is required by this report.

[Machine-readable provenance and assumptions](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_CURRENT_full_workload_bound_and_target_interpretation_CPU_v1.json).
