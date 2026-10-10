# Active large-SFT optimization plan

Updated: 10 October 2026, 20:31 IST. Large SFT only; the other three recipes remain parked.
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
| Current combined original-six screen |6 Adam updates /37.711s /17.055% useful MFU, same-interval1907.459W. | Short verified observation, separate from the continuous result and quality qualification. |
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
| 1 | Backward direct-P2P prefetch, V6. | Independent source review and actual CPU admission pass. The original-six V6 job stopped before training: its rank-script run called the guard before its definition executed. Retain failure; prepare a V7 actual __main__ regression and independent review before retry. No performance/finite result exists for V6. Verify reverse collective order,826 async/1 synchronous raw gathers,1661 broad protocol joins, terminal slot epochs414/413, storage retirement, cleanup, common interval and one finite terminal pass. Advance to600s only for a material supported milestone. |
| 2 | Exact-input frozen MLP replay cache. | Component V2 review passes; learner integration is being prepared. Preserve native input VJP and fresh autograd contexts, require exact BF16 input equality before each hit, and prove the grouped gate/up sibling lifecycle. Retained inputs/outputs cost11.333GB/rank; actual fit and clone/equality overhead remain unknown. Original-six CUDA fit and semantic/update checks precede sustained timing. |
| 3 | Profile the current combined route. | Prepare a bounded source-correlated genuine-update profile; reuse older trace readouts without rereading their large raw traces. Use measured critical-path compute/transfer/idle unions to select the next contraction or retention change. Instrumented timing is separate from controlled performance. |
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
[backward preparation](research/sft31-current-P2P-fused-pack-sustained-resume-20261010-integration-backward-prefetch-guide-v6.md),
[cache preparation](research/sft31-current-gate-up-base-cache-resume-20261010-guide-v2.md),
[residency design](research/large-SFT-full-packed-weight-residency-design-20261010-v1.md).
[Open progress](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).

Do not mark the goal complete until its performance and quality criteria are
actually achieved and remaining hardware limits are supported by measurements.
