# Native projection hardware counters on both architectures

Both captures are closed. Twenty-four unchanged native Marlin operations cover
the six retained QKV/MLP matrices at 640 and 8,192 rows. CPU433/435 independently
verify the original source snapshots, all 66 captured kernel identities/counters,
and the saved outputs against the original FP64 references. Nine focused CPU
regressions pass. Full-output finiteness and equality to unprofiled native output
are checked by the GPU workers; the CPU numerical audit covers the original
64 rows and all output columns per matrix.

The original QAT weights/scales, BF16 inputs/outputs and non-atomic FP32
accumulation remain. This changes no serving policy. The 640-row case is a
controlled operation geometry, not evidence of an actual serving batch or
32K model execution. All tensors, profiler reports and per-run caches stay on
`/alex`; this diagnostic uses its own 20 GiB admission guard and creates no
ADK workspaces. The pending full-serving placement exception remains separate.

| Cold-cache operation diagnostic | RTX 5090 | RTX 4090 |
| --- | ---: | ---: |
| Large-row tensor activity, six matrices | 81.28–97.32% | 41.15–47.64% |
| Large-row DRAM throughput, six matrices | 4.48–10.12% | 5.35–13.37% |
| Dense-equivalent kernel rate at 8,192 rows | 175.43–237.57 TFLOP/s | 134.12–170.50 TFLOP/s |
| Total captured kernels | 33 | 33 |

The complete [comparison](cross_architecture_comparison.json) includes every
matrix, row count, kernel duration, DRAM/L2 byte total, occupancy, scoreboard
counter and replay count. Matched 4090/5090 kernel-time ratios range from
1.146 to 1.506 across the twelve shapes. These are separate serialized captures
with uncontrolled boost clocks, not simultaneous serving measurements.

The current Nsight installation exposes different DRAM counter names on GB202
and AD102; the [actual chip queries](CPU_metric_query.json) verify all nine
requested names on each architecture. Each captured kernel requires three
counter passes. `--cache-control=all` flushes caches for replay and
`--clock-control=none` leaves clocks alone. NCU serializes kernels and these
times exclude serving launch gaps. Kernel-equivalent TFLOP/s can exceed the
fixed reference-clock denominator under boost and is not reported as MFU.
There is no new same-window serving power, energy, PCIe or bandwidth result.

The [Nsight profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
states that pipeline metrics vary by architecture. The 4090's lower tensor
activity cannot be treated as directly removable compute time. NVIDIA's
[Ada specification, page 30](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)
and [Blackwell specification, page 47](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
support the existing dense BF16/FP32-accumulation references of 165.2 and
209.5 TFLOP/s. No arithmetic precision or MFU denominator is changed.

These counters weaken a pure DRAM-bandwidth explanation for the tested
projections. They lower the priority of another transport-only Marlin rewrite;
actual supplied concurrency, CPU submission gaps, attention and mixed-batch
geometry remain useful investigation targets. They do not establish a physical
hardware ceiling or a whole-model speedup. The next kernel profile should
separate global-KV traffic from attention tensor/softmax/packing costs using
the retained near32K inputs and unchanged numerical gates.

GPU430 exits 1 after 41.34 seconds **after** all twelve native operation gates
and the profiler capture complete. Its original CSV reader incorrectly expects
NVTX names to replace kernel names; the installed exporter prefixes them.
The exact original queue, error, exports and raw report remain retained. The
corrected reader admits exact declared range prefixes and native Marlin names.
The first CPU closure then fails at Torch import because its read-only container
has no writable temporary directory. Its successor catches the differing short
versus demangled native-name format before numerical execution. Both failures
and source snapshots are retained. CPU433 adds an Alex-backed temporary path,
compares the exact template values/IDs/counters, and closes in 4.93 seconds.
Neither correction repeats GPU execution or relaxes a numerical threshold.

GPU434 then exits 0 after 29.35 seconds on the 4090 with the corrected reader.
CPU435 closes in 4.85 seconds. See the independently closed
[5090 audit](sm120_closed_audit_v433.json), [4090 audit](sm89_closed_audit_v435.json)
and [combined summary](summary.json). The GPU containers receive only their
assigned UUIDs. Their scoped profiling capability satisfies the existing
`RmProfilingAdminOnly=1` policy; driver configuration and unrelated services
remain unchanged. Queue admission/completion snapshots and original failures
are retained alongside both captures.

The best audited ADK short screen remains 36.45–36.51% useful MFU, with 64,134
uncached prefill tokens/s, 17,230 sampled output tokens/s, 2,718 W and aggregate
1,887/520 GB/s DRAM read/write over its original 120 seconds. These are reused
V312 measurements, not metrics from this operation diagnostic. The full quality
comparison remains inconclusive. Above 50% over 600 seconds and every minute,
same-window requested metrics, useful near32K occupancy and zero-loss task
quality remain unqualified; the goal is active.
