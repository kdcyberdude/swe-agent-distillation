# Native MTP2 ADK performance screen

V253 completes successfully after both V255 native committed-position
witnesses pass. Each reconciles all five response IDs, actual cache hits,
generated tokens, final cursors and canonical target FLOPs. The original
V251 constructor failures remain retained. [V255's audit](../mtp_committed_positions_v255/closed_audit.json)
provides accounting evidence, without task-quality or performance promotion.

The screen retains V190's original QAT target weights/tokenizer, BF16,
local2D attention policy, native V2 graphs, uni/async execution, DP6/API6,
B128/P8192, eight workspace setup slots, original actor sampling/tools,
32K combined context ceiling and exact initial learned16K compaction bytes.
It adds the verified public BF16 Gemma4 assistant with two native MTP drafts
and standard verification, a qualified committed-target-work ledger and
transparent native-call counters. A separately verified read-only mount
keeps assistant model bytes outside source records.

The [admission decision](admission_decision.json) bounds the job to physical
GPUs0–5,24CPU,188GiB Docker/208GiB queue RAM and1800s whole-job time. GPU6 is
excluded. Startup is followed by480s warm-up and120s measured work. The existing
hardware and energy collectors cover the same measured interval. All wall
time and energy, including drafter/rejected/unused work, remain costs; only
committed target work earns useful FLOP credit.

[38 accounting/runtime CPU checks](../mtp_committed_positions_v255/CPU_regression.json)
and [six launcher guards](CPU_launcher_regression.json) pass. The
[CPU pre-admission proof](pre_admission_CPU.json) verifies actual assistant
payloads, both native witnesses, the generated Docker mount/memory arguments
and API port without starting a container or GPU context. The queue recipe
pins346 sources and controls.

The run closes at18:15:06UTC on2026-10-18, exit0, after818.998s whole-job
time. The independent V258 audit verifies26.0645–26.2761% useful MFU,42,904.18
uncached prefill tokens/s,14,603.22 sampled output tokens/s and127 measured
summaries, with zero task/context errors. Mean six-board power is2353.98W,
with282.48kJ observed energy and full power coverage. Same-window aggregate
DRAM read/write is1753.51/386.98GB/s, with all-six DRAM/PCIe coverage passing.
Completed-call output is6771.92 tokens/s, separately from the sampled-token
rate above. Provider calls overlapping measurement have prompt lengths948–30,736 tokens;
the configured combined ceiling stays32,768 and compaction stays16,000.

The [closed audit](closed_audit.json) verifies346 source pins,21 hardware
artifacts, native MTP counter growth on every rank and all1376 attempts in2752
retained snapshots. The [per-GPU readout](per_gpu_work_v260.json) independently
conserves the aggregate MFU/prefill/sampled totals exactly:

| GPU | Useful MFU lower | Prefill tokens/s | Sampled tokens/s |
| --- | ---: | ---: | ---: |
| 0 /5090 | 27.34% | 8629.70 | 2826.98 |
| 1 /5090 | 27.99% | 8328.37 | 3027.21 |
| 2 /4090 | 25.67% | 6523.48 | 1905.31 |
| 3 /4090 | 27.43% | 6682.66 | 2191.49 |
| 4 /4090 | 28.82% | 7263.73 | 2195.68 |
| 5 /5090 | 19.92% | 5476.24 | 2456.55 |

GPU5 has40.16 active requests on average versus78.54/77.80 on the other5090s;
there are no preemptions and almost no queued requests. Two GPU5 lanes first
offer inference after measurement starts. Host usage averages21.52 cores,
with179.28GiB maximum memory, no throttling/OOM events and27.05% I/O-some
pressure. These observations do not isolate a causal bottleneck. The separate
[V261 loaded MTP profile](../mtp_uni_nsys_v261/README.md) is queued to inspect
actual CUDA activity and host launch gaps before selecting the next change.

This short supplied-load screen cannot qualify
continuous600s/all-ten-minute >50% useful MFU, task-accuracy non-inferiority
or a causal speedup over V190's different dynamic trajectories. The existing
zero-loss statistical protocol remains binding. All partial attempts,
failures, trajectories and actor diagnostics remain preserved for closure.
