# Eight-stream component: storage and parallelism addendum

Closed supplemental metadata confirms **24/24 pending-queue snapshots** and **96/96 exact full BF16 FW/dQ/dK/dV comparisons** against the original V3 four-stream references, including signed zero. All six workers closed their streams and performed zero optimizer steps. Timings were discarded; this run adds no speed result.

| Case | Streams | Tensor views | Unique CUDA storages | Deduplicated backing bytes/card |
|---|---:|---:|---:|---:|
| Global | 4 | 28 | 25 | 593,395,712 |
| Global | 8 | 56 | 49 | 899,514,368 |
| Local | 4 | 28 | 25 | 205,422,592 |
| Local | 8 | 56 | 49 | 267,206,656 |

These counts and exact shape/stride/offset/alias sequences agree across all six cards. Deduplication uses device and storage pointer, so a narrow query view still counts its full shared backing. No CPU storage occurs in these particular pending views; this excludes CPU gradient accumulators and other saved tensors. The census is **not a full-model peak or upper bound**.

The prior normal-thread V3 B4/C8/B4 measurements remain unchanged: common six-card elapsed spans improved **41.28% globally** and **24.72% locally** versus the mean baseline. Global eight-stream Torch reserved memory was **4.9921875 GiB**, exceeding the original 4 GiB gate. The supplemental thread policy and observer can alter lifetimes and do not replace that peak. **Eight streams remains disabled; full-model and optimized 32k qualification are absent.**

The observed backward kernel has grid `[1,4,1]`; at most eight of its kernel intervals overlap. Thus this backward-kernel set can have at most **32 CTAs**, touching at most **32 SMs** of 170 on an RTX5090 or 128 on an RTX4090. This bound does not measure whole-GPU occupancy; other kernels and copies may coexist. NVML 100% activity does not mean all SMs perform useful compute.

## Experiment accounting

| Owned experiment | Lease wall seconds | Six-device reserved hours |
|---|---:|---:|
| V8EIGHTSTREAMSIX8767V1 | 8.139715 | 0.013566192 |
| V8EIGHTSTREAMSIX8767V2 | 2.153646 | 0.003589410 |
| V8EIGHTSTREAMSIX8767V3 | 70.316879 | 0.117194798 |
| V8EIGHTSTREAMSIXSTORAGEV1 | 32.204662 | 0.053674437 |

The two failed startups consumed **10.293361 seconds of lease wall time** (0.017155602 six-device reserved hours), separately from successful measurements. V1 compared bare Torch UUID strings to NVML's `GPU-` form; V3 confirmed exact physical PCI/UUID/name mapping. V2 lost a function default while cloning startup bindings. Both failures and their closures remain preserved. Lease hours describe reservations, not active kernel time, energy or matched training elapsed time.

[Detailed census, scopes and evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_eight_stream_fixed_six_storage_and_physics_addendum_v1.json) — SHA256 `5e389770acb2ad4ae5c5e6e9ff4eb057275b4409fe5feae67b8785be8ace4984`. [Normal V3 timing report](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_eight_stream_fixed_six_actual_component_readout_v1.json). [Closed supplemental receipt](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/V8EIGHTSTREAMSIXSTORAGEV1/root_actual_component_closed_v1.json).
