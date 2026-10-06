# Eight versus32 original attention: closed CPU metadata readout

All six cards passed the component gates. The32-stream candidate stays default OFF; these results do not qualify a full model or optimized32k profile.

## Separate timed B/C/B comparison

One eight/32/eight triplet per card/case. Percentages compare C against the mean of the two B controls. FW/VJP timers exclude initial H2D and result inspection, include pageable saved-tensor transfers and ordered CPU accumulation. No repeated confidence interval.

| GPU | Type | Case | B before BW s | C32 BW s | B after BW s | BW reduction | FW+BW reduction | B BW drift |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 0 | 5090 | global | 1.584757 | 0.786976 | 1.550810 | 49.80% | 45.57% | -2.14% |
| 0 | 5090 | local | 0.580683 | 0.485845 | 0.575705 | 15.97% | 15.28% | -0.86% |
| 1 | 5090 | global | 1.599602 | 0.863033 | 1.591912 | 45.92% | 41.72% | -0.48% |
| 1 | 5090 | local | 0.601511 | 0.572704 | 0.611448 | 5.57% | 6.15% | +1.65% |
| 2 | 4090 | global | 1.664165 | 1.710302 | 1.659811 | -2.91% | -2.34% | -0.26% |
| 2 | 4090 | local | 0.588234 | 0.614109 | 0.592865 | -3.99% | -3.68% | +0.79% |
| 3 | 4090 | global | 1.653507 | 1.686692 | 1.642378 | -2.35% | -1.98% | -0.67% |
| 3 | 4090 | local | 0.625467 | 0.621409 | 0.585391 | -2.64% | -2.39% | -6.41% |
| 4 | 4090 | global | 1.663692 | 1.667315 | 1.652807 | -0.55% | -0.59% | -0.65% |
| 4 | 4090 | local | 0.615688 | 0.610443 | 0.595081 | -0.84% | -1.67% | -3.35% |
| 5 | 5090 | global | 1.594655 | 0.825204 | 1.600907 | 48.35% | 43.72% | +0.39% |
| 5 | 5090 | local | 0.619095 | 0.569844 | 0.610145 | 7.29% | 5.22% | -1.45% |

## Untimed selected backward-kernel activity

Only the72 original FP32 efficient-attention backward kernels per case are included. Every selected launch reports grid `[1,4,1]`; the exact symbols match old eight-stream profiles on each card. Forward, copies and CPU drains are excluded from these overlap metrics.

| GPU | Case | Max overlap8 →32 | Union-weighted overlap8 →32 | Profile selected span32 /8 |
|---|---|---:|---:|---:|
| 0 | global | 8 → 32 | 7.367 → 20.633 | 0.391 |
| 0 | local | 8 → 26 | 6.454 → 12.333 | 0.536 |
| 1 | global | 8 → 32 | 7.351 → 19.172 | 0.418 |
| 1 | local | 8 → 26 | 6.513 → 9.298 | 0.712 |
| 2 | global | 8 → 8 | 7.049 → 7.219 | 0.978 |
| 2 | local | 8 → 8 | 6.171 → 6.578 | 0.893 |
| 3 | global | 8 → 8 | 7.128 → 7.328 | 0.973 |
| 3 | local | 8 → 8 | 6.490 → 6.490 | 1.009 |
| 4 | global | 8 → 8 | 7.125 → 7.271 | 0.979 |
| 4 | local | 8 → 8 | 6.113 → 6.690 | 0.910 |
| 5 | global | 8 → 32 | 7.256 → 19.915 | 0.367 |
| 5 | local | 8 → 26 | 5.711 → 10.008 | 0.570 |

Timed peak reserved memory across both cases/all cards was 8.3125 GiB, below the diagnostic12GiB gate. This does not inherit the old4GiB or whole-model capacity proof.

Reported CUDA activity intervals overlap32 ways for global on5090 and at most26 ways for local. On4090 both cases remain capped at eight observed overlaps despite32 software streams. This observation supports a hardware-dependent follow-up; it does not identify the driver, scheduler or resource constraint. The existing eight-stream implementation remains the fallback.

Maximum summed requested grids are128 CTAs for global5090,104 for local5090, and32 for4090. These are sums of in-flight launch grids, not measured resident CTAs or active SM counts. No occupancy, MFU, physical instruction-rate or universal floor is derived. Profiler estimated occupancy fields are ignored.

## Exact scope and provenance

New B/C/B contains96 full-tensor comparisons with192 true `raw_bytes_exact`/`exact_equal` flags. Saved-eight verification covers144 per-label hashes (36 map-equality flags). The untimed C32 profiles add48 raw-tensor comparisons. No raw tensor/model files or full Chrome traces were read. Only hash-bound closed metadata and24 operator summaries of at most8MiB were used.

- [Machine-readable readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_8_vs_32_overlap_CPU_readout_v1.json), SHA `5380f271070d60db0e4e6d256fdcd5e86f8f3c8af28ee2b1f905b198ebb6fd5d`.
- [CPU source](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_8_vs_32_overlap_CPU_readout_v1.py), SHA `76ed5a75d70e329c107c69b0ec1675dd850499407b0427d62826a6028179324a`.
- [Actual32 natural closure](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/V8THIRTYTWOSTREAMSIXASYNCV1/root_actual_component_closed_v1.json), SHA `1e05f3f60266854cee43bb193a11a2a3f1a641d6d35c73ef168e2d7f99939b2a`.
- [Source preparation](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_thirtytwo_stream_fixed_six_async_v1_CPU_preparation.json), SHA `d54b796d9f4271833b5a4fb0f1a72c4559a0d8c2b347b176a3117769a816d10b`.

These component observations do not establish a full-cycle speedup,90% hardware-reference attainment, production admission or a new32k proof.
