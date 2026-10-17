# 32K inference qualification

The priority milestone is a fully verified 32K configuration for Gemma E2B, Gemma 31B QAT, and original Qwen FP8 with **xhigh and MTP k=4**. Original precision and all frozen numerical, operation-speed, and functional-quality gates remain unchanged. **Qualification is incomplete; no optimization is promoted.** Larger contexts are deferred. The 128K comparison already running when priorities changed finished and was audited; no new larger-context run is admitted.

All measured native/candidate pairs use the same vLLM 0.30.0 image and frozen ADK Mini-SWE inputs. The earlier 0.19.1 failures remain retained and receive no Mirage speed credit. Each counted ADK window lasts 1,200 seconds after readiness, including tools, task setup, grading, and orchestration. GPUs 0–5 are reserved exclusively; GPU6 is excluded. The 32K combined ceiling uses a 24,576-token compaction threshold.

| 32K observation | Computed prefill tok/s | Decode tok/s | Six-board mean W | Completed/resolved tasks | Qualification |
| --- | ---: | ---: | ---: | ---: | --- |
| E2B native | 19,343.04 | 164.26 | 462.45 | 16/2 | Valid native window |
| E2B selected Mirage projections | 18,209.29 | 163.96 | 488.18 | 17/3 | Actual dispatch/numerics pass; no decode gain demonstrated; functional quality unqualified |
| 31B QAT native | 3,421.90 | 70.77 | 1,464.49 | 3/1 | Valid native window |
| 31B selected Mirage softcap | — | — | — | — | Operation and actual-model dispatch/numerics pass; full 20-minute window running |
| Qwen FP8/MTP4/xhigh native | 8,676.53 | 44.56 | 1,274.88 | 0/0 | Valid native window |
| Qwen selected Mirage FP8 products | 8,378.43 | 53.96 | 1,292.76 | 0/0 | Actual dispatch/native-BF16/numerics pass; matched replay and full functional qualification ongoing |

Prefill counts uncached computed tokens. Decode excludes the first generated token. These ADK trajectories differ, so the observed Qwen decode increase of 21.10% is **not an equal-work causal speedup**. Both Qwen runs remained on their first task at the deadline. Different completed/resolved task counts do not establish paired quality improvement.

The [32K end-to-end time profile](time_profiles_32k_v1.json) reuses existing evidence without rerunning baselines:

| Native model | Completed decode/window | Completed prefill/window | Outside provider calls/window | Prefix-cache token hit fraction |
| --- | ---: | ---: | ---: | ---: |
| E2B | 48.10% | 1.55% | 48.59% | 85.32% |
| 31B QAT | 87.89% | 7.10% | 3.98% | 91.86% |
| Qwen FP8/MTP4/xhigh | 96.23% | 1.65% | 1.23% | 71.60% |

All observed provider concurrency was one. Outside-provider time includes tools, setup, grading, and orchestration; these categories are not separately attributed. Server decode includes computation, communication, and host waits. The table is not a CUDA kernel breakdown, and its columns should not be added as a complete disjoint accounting. These results prioritize decode/communication profiling for the large models and independent-request concurrency for E2B. Prefix reuse is already enabled and measured, rather than credited as a new Mirage optimization.

A queued native E2B screen compares serial/cold-concurrent/serial controls across six independent sticky replicas using the same six real 4K–26K tool histories and fixed 128-token work. Token IDs, top-five logprobs, and cache work must match before a concurrency gain is reported. A warm repeated-history phase remains separate. A native 31B screen captures CUDA traces on all six GPUs before choosing a layout change. These short diagnostics do not replace final 20-minute measurements or functional checks.

The Qwen matched replay uses one eager engine with explicit native/Mirage/native selectors, the original serving GPU order, original sampled seeds 42/43 plus a greedy control, and 162 fixed-work responses. Every active pipeline stage must execute Mirage in candidate phases and stay native in controls. Exact token IDs/top-five sets, maximum logprob error 0.0005, equal cached-token work, and zero preemptions are required. All 162 responses pass. Conservative bracketing ratios are 1.0706 for greedy, 1.0823 for sampled seed 42, and 1.0812 for sampled seed 43. These are eager diagnostic ratios, not production CUDA-graph speed or full functional quality.

Actual E2B dispatch runs on the three eligible 5090 replicas. All 105 last-real-input FP64 audits pass the unchanged tolerances; native BF16 outputs differ in 1,580 coordinates. The original zero-dispatch 20-minute attempt remains a failed integration. Its dynamic-trace regression led to B1 dispatch inside the runtime operator, preserving native fallback for other shapes. The successful v3 window establishes neither a meaningful speed gain nor unchanged functional quality, so this candidate remains disabled.

Qwen's 96 active state bindings match native BF16 outputs and pass frozen FP64 tolerances. Original input quantization, FP8 weights, FP32 K128 accumulation/scales, BF16 outputs/KV, FP32 SSM, MTP4, and xhigh are preserved. Ten operation shapes pass the unchanged 1.1x cold-speed gate, including execution-counter and input-snapshot overhead; other shapes remain native. Actual execution is on target-model MLP products; draft-model Mirage execution is not claimed.

The 31B softcap extension preserves each intermediate BF16 round of division, tanh, and multiplication. Exhaustive finite-BF16/infinity native-bit equality, NaN-mask, FP64, fresh-stream, and graph-replay checks pass on SM89/SM120. Selected cold operation ratios are 1.40x and 1.57x. This small fusion does not establish a whole-model gain. The first serving screen failed before load on an occupied port; its retry loaded and served rank 0 but then incorrectly requested nonexistent rank 1 because the diagnostic defaulted to six replicas. An isolated controller now defaults to one and retains explicit DP6 behavior. The corrected screen passed actual dispatch and native-BF16/FP64 checks on both output-stage workers; the full 20-minute comparison is running. Both failures remain retained.

The full functional policy remains 1,319 GSM8K, 164 HumanEval, and 18 retrieval cases, with no native-correct example becoming incorrect. Qwen retains both original-policy sampled seeds and natural stopping up to 8,192 tokens within 32K. Gemma retains its frozen greedy limits. Reference answers/tests never enter model prompts. CPU-tested generation/grading code rejects missing pairs, wrong effective workers, and a declared subset presented as full qualification. The first of 32 bounded Qwen shards is queued after the other 32K screens. No full actual-Mirage functional result is available yet.

These are **selected Mirage kernels inside native vLLM, with native fallbacks**. A full persistent model megakernel has not been implemented or qualified. Head/GEMV and Q/K/V norm candidates that failed the 1.1x cold gate remain disabled. The earlier opaque-IR norm timing gains were invalidated; corrected negative measurements and actual compiled native sources remain retained.

[Measurements](tables_v7/measurements.csv), [per-GPU bandwidth/power](tables_v7/per_gpu_bandwidth_power.csv), and [coverage](tables_v7/coverage.json) include all eight native windows and four audited Mirage windows: E2B32K and Qwen32K/64K/128K, with 72 per-GPU rows. Historical larger-context data remains available without advancing that milestone. Configured capacity does not establish useful occupancy: the completed 128K candidate reached 69,586 prompt tokens.

Arithmetic references use explicit accepted-target FLOP ledgers and NVIDIA precision-specific peak denominators, rather than GPU busy percentage. Gemma uses a dense BF16/FP32-accumulate reference; Qwen separates FP8 projections from BF16 modules/attention and brackets GDN mapping. Incomplete work is bounded. Hardware-derived DRAM GB/s, PCIe percentages, and NVML KB/s retain their units. Power integrals exclude the host; the native 31B run's initial power gap is retained without extrapolation. Every counted window passes all six DRAM/PCIe coverage checks.

The next milestone is a selected 32K configuration for each model with matched-workload gains, final 20-minute stability/energy measurements, and complete unchanged functional gates. Larger useful contexts follow only after that result. `campaign.json`, immutable queue receipts, trajectories, provider-call records, generated patches, grader summaries, compiler sources, and external tensor/profile hashes preserve the exact evidence and limitations.
