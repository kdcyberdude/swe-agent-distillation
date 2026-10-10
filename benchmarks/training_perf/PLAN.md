# Active large-SFT optimization plan

Updated: 10 October 2026, 23:01 IST. Large SFT only; the other three recipes remain parked.
The goal is active. This file lists the current decisions; immutable experiment
receipts and the dashboard retain earlier attempts, controls and failures.

## Success criteria

Reach at least **25% weighted useful MFU over 600 continuous productive seconds**
on exclusive GPUs0–5, with genuine optimizer updates and preserved training
semantics. Include backward, communication, optimizer, checks and ordinary
stalls. Report update-window variation, whole-job time and same-interval board
power separately. Continue toward sustained longer training after this milestone.

Useful MFU = original useful model FLOPs / (elapsed seconds × nominal peak).
Use the fixed dense BF16, FP32-accumulation reference of **1124.1 TFLOP/s**
(three 5090s ×209.5 and three 4090s ×165.2). Checkpoint replay, residual products,
packing, scheduling and communication are costs, not useful numerator additions.
This nominal denominator is not proof of an attainable training ceiling.
Keep frozen packed weights on GPUs and communicate directly through P2P;
no FSDP CPU offload or CPU staging is admitted in the productive learner.

## Current measured position

| Scope | Retained observation | Qualification |
| --- | --- | --- |
| Current combined sustained learner | **97 Adam updates /600.220s /17.318% useful MFU /1586.320 input tokens/s**. Same-interval six-board energy1,195,539.657J, mean1991.835W, complete sampled coverage. Seven-update windows17.077–17.591%. | Source/archive/runtime/count/order/cleanup and one saved-state finite pass verified. Duration/accounting verified; numerical/pilot/broader quality and comparable gain held. The25% target is unmet. |
| Backward direct-P2P original-six screen | **6 Adam updates /34.930s /18.412% useful MFU /1686.500 input tokens/s**, same-interval1979.708W. Earlier forward-prefetch screen37.711s/17.055%. | Source/runtime/order/cleanup and one finite Adam6 pass verified; short provisional measurements, no qualified comparable gain or600s claim. |
| Exact-input frozen gate/up replay cache, original-six screen | **6 Adam updates /34.717s /18.526% useful MFU /1696.884 input tokens/s**, same-interval1846.698W. | Source/runtime/equality/grouped-pair/retirement/cleanup and one finite Adam6 pass verified. Actual cache retention10.36–11.33GB/rank fits this screen. Short provisional result; numerical/pilot/broader quality, comparable gain and600s behavior held. |
| Prior continuous observation |65 updates /607.346s /11.475% useful MFU, same-interval1612.340W. | Historical repeated-corpus stress observation; preserve its cohort and source evidence. |
| Qualified cached6 baseline |5.3364% useful MFU /488.797 input tokens/s /120.520s; matching control126.108s. | Scoped pilot-qualified best in its own cohort. Its4.636% throughput gain must not be compounded with the continuous observations. |

Current full child625.382s and outer queue631.792s include setup/export and
are distinct from the600.220s productive interval. The repeated six-batch stress
workload does not establish broader quality or time to equivalent quality.
DRAM, physical PCIe and P2P bandwidth for this interval remain unknown.
A finite state or a similar loss alone does not establish correct gradients.

## Execute, assess, then revise

| Priority | Prepared work | Decision / verification |
| --- | --- | --- |
| 1 | Backward direct-P2P prefetch, V7: short screen completed. | V6 pretraining guard-order failure retained; V7 physical entry, independent review,628-pin actual admission, six genuine Adam updates,827 raw/826 async/1 synchronous gathers,1661 protocol joins,414/413 terminal slot epochs, source/runtime and one finite-state pass close.18.412% useful MFU over34.930s remains provisional. CPU source-probe/output and relative-CLI preflight errors retained and corrected before any data-phase scan. No GPU rerun or finite rescan. Profile before attributing overlap or advancing another600s run. |
| 2 | Exact-input frozen MLP replay cache, V4: short screen completed. | Earlier GPU identity, V3 registry and CPU review-map failures retained. Corrected full-provider review/helper passed;632-pin actual admission, independent reader and one actual source/runtime/finite closure passed. All ranks emit1680 hits/1680 misses/3360 equality checks and840 paired witnesses across warm+six updates. Native input VJP and fresh contexts preserved;18.526% over34.717s remains provisional. Profile before another600s run or a cache/backward-P2P combination. |
| 3 | Profile the sustained ReadyV4 combined route. | V3's19.310s calibration parser failure is retained. V4 passes native compatibility,15 independent source gates and640-pin actual CPU admission. Tiny calibration producer checks pass on all six GPUs; native first-update export then exceeds64MiB on all ranks in40.816s. Retain six incomplete temporary exports, including7–9KiB buffered overshoot. No complete original-six runtime/trace result or verified productive row remains. One retained67.12MB incomplete rank0 file was read/hashed once on CPU: kernel records61.45%, flow17.46%, runtime15.43%, annotations2.48%, overhead0.002% of complete-event bytes. Removing annotations cannot justify complete causal capture. V5 source review and652-pin actual CPU admission pass, but all six native exports still exceed256MiB. Only warmup rows remain; its inherited live/final1GiB total-output guards also conflict with expanded per-rank budgets and mask the primary export errors. Retain all six1.6106GB partial files, C0exit1/38.315s and final stat-only overshoots. Prepare one final otherwise identical V6 full capture with1GiB trace/1088MiB profiler directory per rank and both whole-output8GiB guards. Preserve source128MiB/metadata32MiB and original300s/180GiB limits. Required complete size remains unknown; if this fails, narrow the source-bound layer/phase scope instead of growing caps again. Independent source review and actual root admission precede dispatch. Unsupported standalone CUDA-event activity stays unknown. Decoder2 fixes three confirmed bounded-I/O defects; source/runtime support2 separates producer metadata from the independent raw hash that decoding must verify. Their actual readouts remain held. Use disjoint critical-path compute/transfer/idle unions; instrumented timing remains diagnostic. |
| 4 | Full packed-weight residency alternative. | One final buffer per layer could remove productive raw-weight gathers while preserving adapter FSDP reductions. The tightest conditional reserve is only0.266GiB after removing the two slots. Prepared codec storage, BF16 VJP weights, allocator fragmentation and setup lifetime prevent a fit claim. An owned max-shape or original-six fit screen is required before any600s run. Do not combine this memory budget or hypothetical gain with replay caching. |

The older P2P-only profile reports roughly0.533s exposed backward gather
residence, while much of forward transfer already overlaps compute. Removing
that residence alone cannot supply the remaining25% gap. Its native forward
and VJP scopes overlap other work and cannot be added as a predicted speedup.
A fresh combined-route profile must resolve the remaining critical path.

## Apply the CMU lecture

The [29-page study](research/large-SFT-megakernel-CMU-lecture-20261010-v1.md)
explains task/event scheduling, dependency fan-in, resource limits and progress.
Use separate **input-ready** and **storage-retired** events. Attention softmax
and backward delta require every valid contribution before dependent products.
Preserve masks, ordered GQA reductions and tensor-core products; fuse surrounding
packing only with numerical evidence. A persistent scheduler needs a bounded
queue and an occupancy/progress argument; spinning consumers can block producers.
The lecture's serving/NVLink results are mechanisms, not measurements of our
mixed SM89/SM120 PCIe training system. GPU busy time is not useful MFU.

At the same useful workload and denominator, moving17.318% to25% requires
1.444 times the throughput, or removing30.727% of elapsed cost. This is a
conditional target, not a measured speedup or a claim that all cost is removable.
Prioritize checkpoint replay and the distributed critical path. The
[current application update](research/large-SFT-CMU-application-update-20261010-v3.md)
joins the lecture mechanisms to the closed sustained and short receipts.

## Resource and evidence discipline

Root owns GPU admission, queues, leases and global status/catalog. Full performance
comparisons reserve GPUs0–5; GPU6 and unrelated services stay excluded. Check
owners and leases before dispatch, preserve running imported sources, prepare a
bounded successor, release leases after completion and analyze on CPU. Current
CPU agents use43–45; root actual readouts use46 and metadata coordination47.
Low utilization does not make an owned or leased card available.

Separate operation numerical accuracy, saved-state integrity, pilot training
quality, broader quality and time/energy to equivalent quality. Reuse unchanged
references, declare tolerances before evaluating arithmetic changes and reserve
longer quality checks for proposed milestones. Never relax a failed gate to
promote a result. Missing evidence remains unknown; a flat graph is not a limit.

Refresh the local dashboard quietly after experiments and decisions. Defer heavy
refresh during controlled comparisons; never enable chat GPU telemetry or rerun
training for the dashboard. Keep only current decisions here, and retain source
snapshots, failures and receipts for reproducibility and reversions.

Current [sustained observation](research/sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-closed-observation-v3.json),
[interval variation](research/sft31-current-P2P-fused-pack-sustained-readout-resume-20261010-interval-variation-v1.json),
[backward preparation](research/sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-guide-v7.md),
[retained cache launch failure](research/sft31-current-gate-up-base-cache-resume-20261010-actual-failure-observation-v2.json),
[closed cache observation](research/sft31-current-gate-up-base-cache-resume-20261010-closed-observation-v1.json),
[held source-registry review](research/sft31-current-gate-up-base-cache-resume-20261010-independent-learner-review-v3.json),
[diagnostic profile design](research/sft31-current-combined-route-profile-resume-20261010-design-v2.md),
[retained calibration failure](research/sft31-current-combined-route-profile-resume-20261010-actual-failure-observation-v3.json),
[retained native export failure](research/sft31-current-combined-route-profile-resume-20261010-actual-failure-observation-v4.json),
[retained256MiB/outer1GiB failure](research/sft31-current-combined-route-profile-resume-20261010-actual-failure-observation-v5.json),
[residency design](research/large-SFT-full-packed-weight-residency-design-20261010-v1.md).
[Open progress](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).

Do not mark the goal complete until its performance and quality criteria are
actually achieved and remaining hardware limits are supported by measurements.
