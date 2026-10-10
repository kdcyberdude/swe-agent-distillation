# Active training and GRPO inference optimization plan

Updated: 11 October 2026, 03:05 IST. Large SFT and both GRPO inference tracks are active; small SFT remains parked.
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
| Placement plus exact-input replay cache | **6 Adam updates /32.052s /20.066% useful MFU /1837.979 input tokens/s**. Same-interval six-board62,602.928J, mean1953.198W, complete sampled coverage. | Outer exit0, source/archive/runtime/lifetime/all42 row witnesses and one saved-state finite pass verified. Short candidate-only new reduction cohort; numerical/pilot/broader quality, comparable gain, fit and600s behavior held. |
| Current combined sustained learner | **97 Adam updates /600.220s /17.318% useful MFU /1586.320 input tokens/s**. Same-interval six-board energy1,195,539.657J, mean1991.835W, complete sampled coverage. Seven-update windows17.077–17.591%. | Source/archive/runtime/count/order/cleanup and one saved-state finite pass verified. Duration/accounting verified; numerical/pilot/broader quality and comparable gain held. The25% target is unmet. |
| Backward direct-P2P original-six screen | **6 Adam updates /34.930s /18.412% useful MFU /1686.500 input tokens/s**, same-interval1979.708W. Earlier forward-prefetch screen37.711s/17.055%. | Source/runtime/order/cleanup and one finite Adam6 pass verified; short provisional measurements, no qualified comparable gain or600s claim. |
| Exact-input frozen gate/up replay cache, original-six screen | **6 Adam updates /34.717s /18.526% useful MFU /1696.884 input tokens/s**, same-interval1846.698W. | Source/runtime/equality/grouped-pair/retirement/cleanup and one finite Adam6 pass verified. Actual cache retention10.36–11.33GB/rank fits this screen. Short provisional result; numerical/pilot/broader quality, comparable gain and600s behavior held. |
| Hardware-aware whole-example placement | **6 Adam updates /33.728s /19.068% useful MFU /1746.603 input tokens/s**, same-interval2023.402W. | Source/runtime/all42 witnesses and one finite Adam6 pass verified through CPU recovery. Original outer failure retained; whole-job enforcement peaks/coverage and fit unknown. Numerical/pilot/broader quality, comparable gain and600s behavior held. |
| Fresh original-assignment control | **6 Adam updates /36.657s /17.545% useful MFU /1607.044 input tokens/s**, same-interval1909.019W. | Source/archive/runtime/cleanup and one finite Adam6 pass verified. Same fixed batches/checkpoint/objective/hardware as placement; short provisional control, no qualified gain or600s claim. |
| Prior continuous observation |65 updates /607.346s /11.475% useful MFU, same-interval1612.340W. | Historical repeated-corpus stress observation; preserve its cohort and source evidence. |
| Qualified cached6 baseline |5.3364% useful MFU /488.797 input tokens/s /120.520s; matching control126.108s. | Scoped pilot-qualified best in its own cohort. Its4.636% throughput gain must not be compounded with the continuous observations. |

Current full child625.382s and outer queue631.792s include setup/export and
are distinct from the600.220s productive interval. The repeated six-batch stress
workload does not establish broader quality or time to equivalent quality.
DRAM, physical PCIe and P2P bandwidth for this interval remain unknown.
A finite state or a similar loss alone does not establish correct gradients.

## Execute, assess, then revise

The placement plus exact-input replay sustained test is now running on exclusive GPUs0–5 (queue start21:29:13.859047UTC). It stops at the first completed Adam update after600 productive seconds, with900s/512-update bounds. Actual root admission and the actual-N CPU reader are reviewed. No sustained result or quality promotion is available while this run is active.

| Priority | Prepared work | Decision / verification |
| --- | --- | --- |
| 1 | Assess combined placement and exact-input gate/up replay. | The original-six screen closes20.066% useful MFU over32.052s. Source/runtime/count/order/lifetime and finite state pass; no comparable qualified gain. Review repeated-corpus cache retirement and memory lifetime before admitting a separate bounded600s observation. Preserve numerical/pilot/broader quality holds. At the same rate,25% still needs about1.246× throughput; the short result does not prove that rate sustainable. |
| 2 | Reduce repeated frozen replay work. | Exact-input gate/up cache V4 already closes its short18.526% screen with native VJP and fresh contexts. Keep it separate until a combined fit/lifetime argument and matched comparison. The new one-layer decoded-VJP-weight reuse design is secondary: preserve BF16 bytes/native matmul and consumer retirement; its largest-layer dense storage alone is1,067,974,656B. No implementation, fit or gain qualification yet. |
| 3 | Backward direct-P2P prefetch, V7. | The separate original-six screen closes source/runtime/order/cleanup and one finite pass at18.412% MFU over34.930s. In the current diagnostic, GPU2 raw-P2P-alone is0.576s, about8.9% of its bracket. Communication alone cannot establish25%; preserve the two-slot lifetime and collective-order contract when combining changes. |
| 4 | Combined-route attribution completed. | V6 C0, support5 actual source/runtime/count/cleanup closure and decoder3 raw SHA/calibration/correlation all pass. Source5 reuses verified source3 with zero archive reads. Six production traces are independently read once; actual counts close six Adam updates. Disjoint cells identify GPU2 as the largest bracket and preserve unknown work. Retained reader failures did not require another GPU run. Instrumented timing promotes no MFU, bandwidth, comparable gain or quality. |
| 5 | Full packed-weight residency alternative. | One final buffer per layer could remove productive raw-weight gathers while preserving adapter FSDP reductions. The tightest conditional reserve is only0.266GiB after removing the two slots. Prepared codec storage, BF16 VJP weights, allocator fragmentation and setup lifetime prevent a fit claim. Require an owned fit screen; do not combine this budget or hypothetical gain with replay caching. |

The separate [placement observation](research/sft31-current-placement-postcheck-recovery-resume-20261011-closed-observation-v2.json)
and [matching control](research/sft31-current-placement-matching-control-resume-20261011-guide-v1.md)
retain their original attempts and CPU readout recoveries. Source/runtime and
finite-state checks pass; the failed placement outer receipt remains visible.
No GPU training was rerun to repair either reader. These short observations
retain separate cohorts and unqualified numerical/training-quality comparisons.

The [combined result](research/sft31-current-placement-replay-combined-resume-20261011-closed-observation-v1.json)
verifies one shared Ready factory, both compiler callbacks, exact remapped inputs,
joint cache retirement and all42 row witnesses. The actual outer completed
successfully. Root CPU readout closes source/archive/runtime and exactly one
351,104,240-byte finite pass; all1320 Adam counters equal6. Productive32.052s,
whole child63.455s and queue70.819s are separate scopes. Sampled board peaks and
RSS are observations, not a universal fit guarantee. Numerical, quality,
comparable performance and sustained qualification remain held.

Stage-local [pipeline parallelism](research/large-SFT-stage-local-pipeline-feasibility-20261011-v1.md)
remains a separate architectural study: resident layers remove weight gathers,
but six examples impose fill/drain bubbles and optimizer barriers. Do not infer
its performance from communication volume alone.

The older P2P-only profile reports roughly0.533s exposed backward gather
residence, while much of forward transfer already overlaps compute. Removing
that residence alone cannot supply the remaining25% gap. Its native forward
and VJP scopes overlap other work and cannot be added as a predicted speedup.
The current combined-route profile now supports prioritizing compute and work
distribution. Collective-arrival causality and physical bandwidth remain unknown.

Choose the next experiment from exposed time on the last-finishing rank:

| Trace finding | Next bounded candidate |
| --- | --- |
| Repeated frozen gate/up products during replay | Reuse the separately verified exact-input output cache; retain native input VJP and fresh contexts. Check maximum-shape fit before combining caches. |
| Backward raw-weight readiness stalls with independent VJP work available | Test the existing backward two-slot P2P route, preserving collective order, stream fences and failed-join buffer retention. |
| Remaining attention mask/softmax/reduction traffic is exposed | Fuse only that region, with declared numerical tolerances and complete-row fan-in. Existing dS packing and reusable packs are already implemented. |
| A rank arrives late because its represented work exceeds its card capacity | Test whole-example rank remapping with unchanged global batches, loss normalization and Adam order. A token-linear source model gives only a conditional1.15× opportunity; this is not a measured gain. |

Distinguish late collective arrival from slow transfer after all arrivals. The
vocabulary head already selects supervised positions before projecting logits.
Do not count either implemented behavior as a new optimization opportunity.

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

CUDA documents cross-device `cudaStreamWaitEvent` synchronization and peer copies
that avoid host staging when peer access is enabled. This supports the existing
stream/event pipeline: payload stays on GPUs, with distinct input-ready and
consumer-retired dependencies. The retained capability inventory advertises no
native peer atomics; a scheduler must not assume a shared remote atomic queue.
[Primary CUDA multi-GPU semantics](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html).

At the same useful workload and denominator, moving17.318% to25% requires
1.444 times the throughput, or removing30.727% of elapsed cost. This is a
conditional target, not a measured speedup or a claim that all cost is removable.
Prioritize checkpoint replay and the distributed critical path. The
[current application update](research/large-SFT-CMU-application-update-20261011-v5.md)
joins the lecture mechanisms to the actual six-rank disjoint profile and retained
continuous and short receipts.

The quiet dashboard uses retained receipts and compact readouts. New short
observations add provisional MFU/power points without changing qualified steps.
All four cards and their actual IST time axes remain. Component improvements
do not become whole-cycle GRPO utilization or speedup points. Verify evidence
links and preserve existing points after publication. No training reruns for charts.

## Parallel GRPO inference work

The latest user request resumes **small and large GRPO inference** alongside
large SFT. Retained current evidence does not yet establish the estimated70%
inference share for either complete cycle. Measure prefill, decode, sampling,
communication, task/reward work and genuine learner updates separately. Keep
historical cohorts separate. Both current recipes still have **no qualified
complete-cycle result yet**; a fast inference component does not close that gap.

| Track / owner | Current evidence and next decision |
| --- | --- |
| Small GRPO / root | The real registered vLLM op and installed Punica.add_expand body pass the CUDA-graph screen: packed12288+12288 is3.002× faster with current FP32 scratch; BF16 scratch is a separate conditional3.972× test. All six represented-input reference checks pass, all12 pairs favor each case,654 eligible eager/warm/capture calls and0 fallbacks. The full Punica constructor/compiler/profile/actor were not exercised. Next verify private pre-capture installation in the original bounded actor, actual inputs, adapter, sampler and request before whole-actor timing. Eager smaller shapes can regress; fullcycle gain remains unknown. |
| Large GRPO / CPU45 | Serving already retains prepared Marlin weights and merges gate/up. Private original-actor startup assembly passes independent source review8 gates/17 negatives. Reuse the exact current-boot checkpoint fullhash after stat identity; root still admits native-library identity, original UUID/lease/port ownership and externally enforced300s startup. Then obtain actual serving M1 reference. Native resident small-M Marlin→activation→down and graph coverage are the targets. Historical learner M1024 timing is incompatible. Preserve W4A16, rank32, K6 and32768 context. |
| Large SFT / root; source review CPU43, actual-N reader CPU44 | Combined placement/replay original-six source/runtime/finite closes20.066% MFU. The sustained successor is running exclusively with cyclic placement, per-pass cache retirement and first complete update after600s. Actual root source admission and the actual-N reader are reviewed;25% over600s remains unmet pending measurement and qualification. |

For decode, compare useful bytes and actual latency against same-shape sustainable
memory service as well as useful FLOPs. Batch-one decoding may be bandwidth-bound;
GPU busy time is not MFU. A larger megakernel must retain efficient tiles, complete
reduction fan-in and progress, with distinct input-ready and storage-retired events.
Reuse graphs and GPU-resident weights/KV where already implemented. New fusion
must demonstrate an exposed cost reduction before whole-actor integration.

Use cheap semantic/finite screens first, then paired warm timing on a leased card.
Arithmetic changes require declared numerical tolerances and represented-input
references. Source-only work has no measured gain. Small TRAIN29 zero-variance
skips remain intact; do not manufacture learner updates by changing rewards.
Longer complete-cycle and quality checks follow promising qualified components.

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
