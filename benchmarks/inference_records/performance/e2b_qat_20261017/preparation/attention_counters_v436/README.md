# Global attention traffic at near32K context

Both architecture captures and independent CPU audits are closed. GPU437/439
exit 0 after 33.50/22.50 seconds; CPU438/440 exit 0 after 3.84/4.91 seconds.
Fourteen operation cases cover 16 captured kernels. The CPU closures verify
23,330,816 saved BF16 output values against the original FP64 tail oracle,
including every query row and output column, and reconcile raw counter IDs,
kernel names and units. Seventeen focused CPU regressions pass.

Inputs are the original controlled-retrieval capture: 31,426–31,485 valid KV
positions, eight query heads, one KV head, head size 512, BF16 and causal
attention. The 64/80/128 contexts have physically disjoint pages with repeated
represented values. Unused final-page slots contain NaNs. The q5 native/M32
comparison uses the existing screened host tile; native q1 at 128 contexts
is the additional control. Neither the model nor its serving policy changes.
This is not an ADK actor campaign or a sustained inference measurement.

| Architecture and q5 contexts | Native/M32 kernel-time ratio | Native/M32 DRAM throughput | M32/native DRAM read bytes | M32/native L2 requested bytes |
| --- | ---: | ---: | ---: | ---: |
| 5090, 64 | 1.454 | 55.81% / 79.88% | 0.985 | 0.756 |
| 5090, 80 | 1.480 | 63.08% / 92.23% | 0.988 | 0.756 |
| 5090, 128 | 1.106 | 72.14% / 77.98% | 0.977 | 0.756 |
| 4090, 64 | 1.169 | 84.45% / 96.61% | 0.979 | 0.667 |
| 4090, 80 | 0.765 | 96.77% / 73.11% | 0.988 | 0.667 |
| 4090, 128 | 1.015 | 96.60% / 96.54% | 0.985 | 0.667 |

Ratios above one mean M32 is faster. These serialized cold-cache profiler
times agree in direction with the retained V315 graph timing results but do
not replace unprofiled performance measurements. Native q1 reaches
95.68%/96.67% time-weighted DRAM throughput on 5090/4090, including its segment
reduction. Full per-kernel metrics and paired ratios are in the
[comparison](cross_architecture_comparison.json), with independently closed
[5090](sm120_closed_audit_v438.json) and [4090](sm89_closed_audit_v440.json) records.

The measured DRAM reads are close to one ideal scan of all valid K/V values
per query group. Native q5 requests about three such payloads from L2; M32
requests about 2.27 on 5090 and 2.00 on 4090. Thus query grouping reduces
duplicated cache traffic without eliminating multiple full DRAM scans: those
scans were already largely served through cache. The retained 4090 regression
at 80 contexts remains material despite lower L2 traffic. Wave scheduling,
per-block work and latency are possible explanations, not established causes.

These observations weaken a wider-tile-only route to the remaining whole-model
MFU gap. They do not establish a hardware ceiling. The prior M64 prefill
attempts exceed the 101,376-byte shared-memory limit, and the prior q5 split-KV
and grouped candidates are slower or offer no material advantage over the
current guard. Those unchanged failures are reused; no duplicate experiment
or broader architecture/count policy is admitted here.

All numerical gates precede profiling: normalized RMS at most 0.0078125,
maximum excess over the nearest-BF16 representation floor at most 0.0625,
and M32/native RMS at most 0.015625. Every profiled output word must also match
its own unprofiled operation. CPU closure rederives the numerical metrics from
saved outputs and the byte-verified V315 oracle. The original target precision,
kernel bodies, masks, softmax and reduction policy remain.

NCU 2026.1.1 uses nine chip-verified metrics, three-pass kernel replay,
`cache-control=all`, `clock-control=none` and explicit unified-attention/reducer
kernel filters. Counter exports preserve both native names and exact NVTX
operation ranges. Profiling serializes work, alters cache state and excludes
serving waits. DRAM/L2 ratios exclude the ideal floor's query/output/scratch
overheads and are not useful MFU or same-window serving power/bandwidth results.

Each run reserves only its assigned physical GPU0 or GPU2, four CPUs, 22 GiB
Docker/24 GiB queue RAM, 12 GiB device memory and 600 seconds total. Actual
reserved GPU memory stays within the declared cap. The 4090 capture waits for
the existing six-card owner to close before admission. Original tensors,
outputs, NCU reports and per-run caches remain on Alex; source, result, queue
and counter metadata are retained in Git-trackable records. No actor workspace
or new model output is created, and no ADK disk guard is reduced.

The [native MTP source follow-up](../mtp_depth_source_v441/README.md) finds that
Gemma4 already selects fused multi-step drafting in the installed source.
Extra draft tokens still execute the assistant stack. A native proposer/target
phase profile is a better next diagnostic than blindly increasing draft depth
or implementing the same fusion again. That follow-up does not admit a new
draft depth or qualify an actual running graph mode.

The best audited ADK screen remains 36.45–36.51% over its original 120 seconds:
64,134 uncached prefill tokens/s, 17,230 sampled output tokens/s, 2,718 W and
aggregate 1,887/520 GB/s DRAM read/write. These reused V312 metrics are separate
from this diagnostic. The prepared host/setup serving trial still requires
64 GiB of Alex headroom or the pending explicit placement exception. Sustained
600 seconds/all ten minutes above 50%, same-window requested metrics, useful
near32K occupancy and original zero-loss task quality remain unqualified.
