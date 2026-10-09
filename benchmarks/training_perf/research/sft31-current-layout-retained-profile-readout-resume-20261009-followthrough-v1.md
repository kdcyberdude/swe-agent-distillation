# Current large-SFT retained bottlenecks

The current240-layout capture and CPU attribution both closed C0. All six8,821-call companion joins and host-clock brackets pass. This is passive update6 attribution, not a new performance or quality result.

| Rank | Update s | Compute union s | NCCL union s | Copy union s | No tracked GPU event s | Prep host union s | Direct source events |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22.782 | 6.303 | 19.063 | 6.071 | 0.376 | 10.726 | 34.83% |
| 1 | 22.775 | 6.275 | 19.274 | 6.062 | 0.313 | 10.983 | 33.95% |
| 2 | 22.724 | 8.664 | 15.860 | 8.742 | 1.305 | 11.157 | 34.79% |
| 3 | 22.732 | 10.587 | 11.106 | 6.827 | 2.372 | 13.818 | 34.79% |
| 4 | 22.788 | 7.780 | 17.669 | 9.268 | 0.714 | 10.762 | 34.81% |
| 5 | 22.734 | 6.923 | 18.728 | 5.808 | 0.364 | 10.677 | 34.83% |

Unions overlap. NCCL/copies count as GPU busy, so busy is not useful MFU. No tracked GPU event does not establish GPU availability. Differences among ranks do not establish a critical rank or hardware-only imbalance.

| Priority | Observed opportunity | Next decision |
|---|---|---|
| 1 | Native preparation:10.68–13.82s host union;4.98–5.92s directly bound GPU union. Pageable HtoD kernel sums5.12–6.14s. CPU layout is now only33–40ms. | Screen one actual immutable group for cheaper bounded staging or selected prepared residency while retaining original I32/BF16/Marlin math and caps. Existing companion descriptors are the next cheap dependency; tensor/GPU admission remains root-owned. |
| 2 | NCCL union11.11–19.27s; backward overlap8.42–15.47s. Prefetch-associated NCCL8.38–8.53s already overlaps compute1.73–4.85s. | Identify exact gathered ownership/dtypes before changing representation or overlap. Native packed/scales occupy4.5 bits per weight; its28.125% byte ratio to BF16 is conditional representation math, not observed communication savings. |
| 3 | Non-NCCL union6.28–10.59s; dominant Marlin kernel sums3.31–5.53s and float-attention sums1.51–2.40s. | Tune unchanged arithmetic on matched shapes/devices first. Precision/fused attention requires the affected forward/backward and quality gates. No compile-only speed claim. |
| 4 | Layout33–40ms, clip54–57ms, Adam4.7–6.4ms, final sync0.16–2.84ms. | Lower priority; no new standalone fusion experiment justified here. |

These scopes rank plausible opportunities; none is qualified removable time or a predicted speedup. The source confirms cache hits avoid CPU transposition but GPU preparation misses still call q_layout.to(device), s_layout.to(device), repack and scale permutation. Async pageable copies do not automatically overlap, and pinning every16.5GB CPU cache is not a justified next step. A promising bounded operation still needs the original matched six-update measurement and applicable correctness/quality evidence.

Direct source coverage is33.95–34.83% of uniquely runtime-correlated GPU events; remaining indirect/autograd ownership is unknown. Counts are not time coverage. Every companion source label is exact, but compact outputs aggregate classes and do not retain per-group or per-collective payload details. Reuse the existing companion metadata before further profiling; no GPU rerun is needed to repair a report.

All CPU trace brackets pass on one boot with actual baseTimeNanoseconds. Observed host start spread is0.063565s and end spread0.001818s. GPU clock calibration remains unqualified; no critical rank is assigned. NCCL wire BW, DRAM/PCIe utilization, exact exposed critical costs, profiler perturbation, fresh numerical/quality qualification and hardware limits remain unknown.

The original workload/objective/six updates remain fixed. The user’s10× request concerns useful compute and memory/PCIe utilization; the historical forced whole-job walltime target is superseded.

Evidence: [sft31-current-layout-retained-profile-readout-resume-20261009-result-v1.json](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-layout-retained-profile-readout-resume-20261009-result-v1.json), [actual CPU receipt](/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/sft31_current_layout_retained_CPU_attribution_resume_20261009_v1/receipt.json). CPU attribution cost134.373s; this followthrough reads parsed small outputs only.
