# Hardware envelope, attained rates and the next performance target

**Next acceptance target: at least90% of the layout-matched sustained reference for eligible kernels and transfers, with the existing exact gradient/state gates unchanged.** This is an engineering target. A universal fastest complete-cycle time remains unearned.

## Hardware envelope

This host has5090s on GPU0/1/5 and4090s on GPU2/3/4. All selected links negotiatedGen4x16:31.5077 GB/s per direction after128/130 encoding, before transaction overhead and shared host cuts. StockNCCL communication uses the established no-P2P/SHM route; this is a host configuration fact, not a universal GeForce claim.

For dense BF16 with FP32 accumulation, use `P=512*SM*f_clock`; CUDA FP32/TF32 use `256*SM*f_clock`. NVIDIA nominal BF16 rates are209.5/165.2 TF/s, distinct from FP16-accumulation419/330.3 or sparseAI TOPS. Live clocks can exceed nominal boost. Firmware-reported maxima define a conditional configuration envelope:269–273 TF/s for these5090s and204–205 TF/s for4090s. They are not sustained frequency or an immutable physical limit. [NVIDIA architecture tables](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [saved host inventory](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_hardware_roofline_passive_inventory_v1.json).

## Corrected empirical reference

ROOT completed and naturally closed the fixed-six probe. Each GPU used the sameCOMMON deterministic/CUBLAS4096:8 settings, BF16 reduced-precision reductionoff, synthetic operands and preallocated output. The corrected RHS is contiguous`[K,N]`, matching the original dense input-VJP layout. These are dimension/layout references, not a measurement of nativeW4 forward, the attention kernel, allocation or the complete model. [Actual owned closure](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/HARDWARECAL6V3/root_actual_calibration_closed_v1.json).

Rates below are TFLOP/s. Each VJP cell shows **measured /90% target**. Gate/up shape is1024×21504 times21504×5376; down is1024×5376 times5376×21504.

| GPU | Card | Large8192-square measured | Gate/up VJP | Down VJP |
| --- | --- | ---: | ---: | ---: |
| 0 | RTX5090 | 241.88 | 240.88 / 216.79 | 235.67 / 212.10 |
| 1 | RTX5090 | 240.38 | 239.58 / 215.62 | 234.81 / 211.33 |
| 2 | RTX4090 | 148.83 | 107.31 / 96.58 | 148.16 / 133.34 |
| 3 | RTX4090 | 149.66 | 116.21 / 104.59 | 157.18 / 141.46 |
| 4 | RTX4090 | 149.91 | 114.52 / 103.07 | 154.88 / 139.39 |
| 5 | RTX5090 | 219.74 | 248.22 / 223.40 | 242.73 / 218.46 |

The controlled six-GPU common-interval rates and targets are:

| Phase | Attained |90% target |
| --- | ---: | ---: |
| BF16 8192×8192×8192 | 887.608 TF/s | 798.847 TF/s |
| BF16 1024×21504×5376 | 633.433 TF/s | 570.089 TF/s |
| BF16 1024×5376×21504 | 872.479 TF/s | 785.231 TF/s |
| pinned_H2D | 124.605 GB/s | 112.145 GB/s |
| pinned_D2H | 106.255 GB/s | 95.629 GB/s |

Per-card devicecopy achieved1.497–1.561 TB/s on5090s and0.910–0.913 TB/s on4090s. Its numerator is logical read-plus-write bytes, not counter-measured GDDR traffic. H2D/D2H rates are pinned synthetic payloads; actual pageable blocking model copies may be slower. Aggregate rates use sum six payloads over the earliest-start/latest-finish host interval, including launch skew and excluding CPU/Gloo barriers. Summing per-card median rates would misstate the shared cut.

All26 passive clock-query intervals are too coarse to be wholly contained within a GEMM phase; phase overlaps are ambiguous. **No measured GEMM-phase average clock or percentage of true peak is claimed.** Idle/startup samples must not be pooled into a GEMM clock median. Firmware-max arithmetic and attained throughput stay separate.

## Component bounds from the actual source counts

CURRENT has144 scheduled calls/24 rounds,715,985 decoder tokens and48,242 selected actions including four zero-advantage padding actions. Audit adds no transformer forward. Direct source BF16 work is118.557 PFLOPs; physical-projection reuse would reduce its arithmetic to84.345 PFLOPs, but that changed algorithm is not implemented or qualified. Unknown decoder/nested checkpoint replay is excluded. [Exact source counts](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/gemma_CURRENT_source_operation_counts_v1.json).

| Conditional component model | Seconds | Scope |
| --- | ---: | --- |
| Fixed-rank directBF16 total maximum | 105.008 | Reported-max clock arithmetic; no round-barrier assumption. |
| Sum24 round maxima, directBF16 | 117.553 | Original assignment, conditional synchronized-round model. |
| Sumroundmax, hypothetical projection reuse | 83.652 | Removes duplicate full-groupFW arithmetic; unqualified. |
| Full-card BF16 + active-edge FastF32 budget | 165.438 | Mathematical active-edge work, threeTF32 products/logical dot. |
| Full-card BF16 + nominal rectangle budget | 224.359 | Submitted rectangles; actual skipped/padded work not measured. |
| Rectangle compute, original4CTA / fourstream16CTA | 2208.147 / 670.103 | Prior original-grid conditional model; no CURRENT occupancy trace inheritance. |
| Ideal-cache H2D / explicit attentionD2H lane model | 104.538 / 28.663 | Gen4x16 encoded maxima, before shared cuts/overhead. |

The source ideal-cache policy has17.429 TB H2D and3.969 TB explicit attentionD2H. Dividing by the calibrated pinned six-GPU reference gives139.871/37.353s; at90% reference it gives155.412/41.503s. These are **traffic/reference ratios**, not measured model-copy phases or complete-cycle minima. Actual traffic, offload/replays, CPU drains and collective staging remain inputs. Compute/copy/full-duplex terms may overlap and must not be blindly added.

For the complete execution, retain the dependency/resource-cut formula`T_min(theta,G)=max(longest path,sum work/resource capacity,mandatory shared-cut bytes/capacity)`. Exact shapes/clock envelopes improve its components; this probe does not supply all replays, actual instruction/DRAM traffic, CPU/SFU costs, collectives or cold setup/export/fresh dependencies. No universal numeric complete-cycleTmin is assigned. [Roofline paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf).

## Acceptance and the measured training result

For an eligible kernel with the same GPU, shape, RHS strides and numerical mode, require rate≥`0.9*reference_rate`, equivalently time≤`reference_time/0.9`. Report allocation/copy/CPU boundaries separately; do not apply large-GEMM rates to tails, attention or nativeMarlin. For comparable controlled six-GPU pinned transfers, the aggregate targets are112.145 GB/s H2D and95.630 GB/s D2H. These reference targets do not require another probe repeat.

The independently qualified CURRENT successful cycle is **8240.728787→2918.557090s,64.58375023% less elapsed time**. Max recorded branch backward is6834.033353→1958.562171s. Complete-minus-max-backward is959.994919s; this is a derived residual covering setup/fresh/phase gaps, **not a measured irreducible floor**. Failed startup/calibration attempts remain separate campaign overhead and are excluded from sustained rates. [Actual CURRENT qualification](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_FAST2_shared_host_MLP_stream_cycle_qualification_v1.json).

Any admitted optimization must retain full144 raw gradients, exact AdamW/RNG/postStep export and original fresh resume checks. CURRENT proof isP4/group5, max8534 tokens. It does not establish optimized32768 capacity, rollout-serving speed, paper-quality gain or an arbitrary maximum GPU-utilization percentage.
