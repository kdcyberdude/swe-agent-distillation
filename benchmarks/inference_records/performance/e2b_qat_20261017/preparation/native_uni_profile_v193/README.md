# Loaded native uni Torch profile

The V193 diagnostic completed after 480 seconds of warmup and 120 seconds of
measurement, with all six raw traces retained. Useful scheduler-observed MFU
was **15.3727–15.4422%**, versus **21.7611–21.8988%** in the earlier unprofiled
V190 screen. These runs have different dynamic trajectories; their difference
does not isolate profiler overhead or establish an executor speedup.

The step ledger records 26,398.4 uncached prefill tokens/s and 8,279.3 sampled
output tokens/s. Completed calls yield 3,121.95 output tokens/s; they omit
unfinished calls. Mean six-board power is 1,782.64 W. There are 57 measured
summaries and zero measured context/task failures. All 336 source pins,
33 hardware artifacts, and 1,287 attempts in 2,574 snapshots verify in the
[closed audit](closed_audit.json).

The existing start-profile timer fired 37.5307 seconds into measurement.
Its 525-second delay begins at driver campaign entry, before collector setup;
the observed clock supersedes the preparer's nominal 45-second description.
The Torch configuration records shapes and detailed annotations, with no
stacks and a cap of 100 profiled iterations plus five delayed iterations.

| Physical GPU | Architecture | Kernel union / short span | Attention / summed kernels | Marlin / summed kernels | Pre-API gap / span |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 5090 | 40.45% | 48.31% | 41.17% | 45.70% |
| 1 | 5090 | 38.58% | 52.59% | 37.48% | 49.27% |
| 2 | 4090 | 65.60% | 55.04% | 34.32% | 27.65% |
| 3 | 4090 | 60.60% | 64.29% | 24.29% | 34.62% |
| 4 | 4090 | 70.03% | 54.56% | 35.28% | 24.54% |
| 5 | 5090 | 44.07% | 49.11% | 40.61% | 42.67% |

The [kernel readout](kernel_breakdown.json) describes only the short captured
spans. The [V197 correlation readout](../../runs_native_uni_launch_gaps_CPU_v197/worker/readout.json)
includes copies and memsets as activity, matches 93.56–96.06% of activity records,
and finds zero invalid launch-clock pairs. Pre-API gaps do not distinguish CPU
computation, scheduling, I/O, or deliberate dependencies. They establish neither
whole-window utilization nor an achievable speedup. Nested CPU scopes overlap.

Docker RAM reaches 187.98 GiB; the measured host interval records 8.00 million
direct-reclaim pages and 18,197 major faults. I/O pressure stalls at least one
process for 34.10% of that interval and all non-idle processes for 8.27%.
No OOM is observed. Neither those counters nor the gap correlation identifies
the causal bottleneck.

The next diagnostic uses a five-second CUDA API/graph capture without Torch
shapes or annotations, admitted only after a CPU lifetime proof and a real
one-GPU export check. No candidate is promoted. Sustained 600 seconds with all
ten minutes above 50% useful MFU and unchanged task accuracy remain unproven.
