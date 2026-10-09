# Active optimization plan

Updated: 09 October 2026, 12:25 IST. The four-recipe goal is active.

## Plan → execute → review

1. Rank work by measured critical-path cost and blocking dependencies.
2. Prepare independent source changes and diagnostics in parallel.
3. Admit a bounded experiment with pinned sources, owners, leases and limits.
4. Retain the result, including failures. Separate numerical checks, pilot
   training quality, broader quality and controlled performance.
5. Refresh the local dashboard and revise this plan at decision boundaries.

Every item must state the decision it resolves. Before longer evaluation, record
its cost and why cheaper retained evidence is insufficient. Keep the next useful
experiment prepared. Source checkpoints and cleanup use focused commits.

## Current cycle

| Priority | Recipe / owner | Evidence and next action | Decision / limits |
| --- | --- | --- | --- |
| 1 | Small GRPO / precision agent; root admits | TRAIN29 stopped at a graph-route guard with one prompt token remaining. Inspect the native FULL-mode dispatch rule and retained witness; prepare a targeted regression if the guard misclassifies a legal route. | Resolve the first local failure before another collector. CPU45, 1 GiB; no GPU retry or full reader merely to confirm missing grades. |
| 2 | Large GRPO / root | Completed request counters report 373.46 s journal persistence in a failed 1810.33 s episode. One-request integrity audit passed. KEEP_SIZE allocation replay was slower; reject it. Inspect whether independent compute can overlap persistence while preserving the acknowledgment contract. | Preserve every fsync-before-ack and exact bytes/recovery. Completed screen: CPU21, 1 GiB, 2.87 s; 512 action fsyncs. All four pairs were slower (median +3.94% time), so no source integration. |
| 3 | Small SFT / kernel preparation agent; root admits | Retained GPU4 profile has 0.512 s attention BMM and 0.192 s row kernels in a 1.980 s kernel union. Prepare narrow attention fusion from retained inputs and incoming gradients. | Establish removable work and forward/backward correctness before a short component screen. Whole-job gain remains unknown. BF16 baseline; no new FP64 training. |
| 4 | Large SFT / source preparation agent; root admits | Cached6 pilot NLL is noninferior; provisional loop rate is 23.45% higher, but the prior timing has concurrent host work. Prepare an isolated performance comparison reusing earned quality evidence where valid. | Same workload, hardware and objective; reserve GPUs0–5. Bound cost and avoid repeating the held-out quality test without a new reason. |

Completed decisions: KEEP_SIZE storage allocation was rejected after all four
pairs slowed down; original durability is preserved.

The eager FP8 forward/input-VJP pair was slower: 2.790759 versus 2.525603 ms.
Keep it rejected. Attribute conversion/GEMM costs before proposing fusion;
byte-preserving fusion alone does not resolve its arithmetic discrepancies.

## Parallel work and scheduling

- Source research/preparation and retained CPU analysis can overlap on assigned
  resources. Root coordinates admissions and shared CPU/RAM/storage costs.
- GPU6 and unrelated services stay outside experiments. An idle leased GPU is
  unavailable; consult `gpu_queue.py status` at dispatch/completion decisions.
- Full six-GPU performance comparisons exclude competing GPU experiments and
  substantial host/storage work. Keep running sources stable.
- Storage comparisons need a quiet filesystem window. The current screen has
  closed; its window is released for dashboard validation and source preparation.
- Dashboard refresh and GPU monitoring remain local and quiet. No chat telemetry.

## Decisions and stopping rules

- Promote a best only with qualification appropriate to the change. Preserve
  provisional/rejected points and incompatible cohorts separately.
- GRPO has no qualified complete-cycle result until genuine learner updates and
  the full rollout/reward/transfer/update/synchronization cycle are measured.
- Reject clearly slower screens before longer training. A failed admission is a
  dependency to repair, not a throughput measurement.
- Build fusion/persistent kernels for measured GPU hot paths. Track compute,
  local-memory, PCIe-cut and serialized-dependency bounds for each fixed workload;
  low MFU or a flat line does not prove a hardware limit.
- Keep the README short; retain experiment details in receipts and historical
  notes. Remove tests only when coverage is demonstrably preserved.

Current evidence and statuses: `../results/training_perf/optimization-stage-status.json`
and [the local dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
