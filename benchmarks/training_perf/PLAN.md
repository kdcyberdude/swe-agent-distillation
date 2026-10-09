# Active optimization plan

Updated: 09 October 2026, 12:50 IST. The four-recipe goal is active.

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
| 1 | Small GRPO / precision agent; root admits | Installed native dispatch and retained continuity identify a legal one-token prompt tail misclassified by the original guard. Targeted correction passes both retained chats and rejects 13 invalid cases; finish its bounded runtime route. | Resolve the first local failure before another collector. CPU45, 1 GiB; no full reader merely to confirm missing grades. Runtime correctness and a genuine learner cycle remain unknown. |
| 2 | Large GRPO / persistence preparation agent; root admits | Integrity audit passed; KEEP_SIZE allocation replay was slower and rejected. The synchronous callback blocks the next dispatch while persisting actions. Inspect caching of repeated immutable manifest hashing and prepare a narrow timestamp decision. | Preserve every fsync-before-ack and exact bytes/recovery. CPU46, 1 GiB; no async protocol integration. Completed replay: 2.87 s, 512 fsyncs; all four pairs slower (median +3.94% time). The 373.46 s writer counter is not verified GPU-idle time. |
| 3 | Small SFT / kernel agent plus independent reviewer; root admits | BF16 softmax/AV packing fusion prepared. CPU arithmetic/layout proof passed; v2 reference binding corrects a caught digest typo without rerunning GPU work. Admit its retained-input screen after independent review. | GPU4 only, 10 GiB GPU, 2 CPU/math1, 8 GiB RAM, 240 s; compile150 s/screen60 s. Exact output and all Q/K/V VJPs first; stop clearly slower pairs. Whole-job gain remains unknown. |
| 4 | Large SFT / root; source preparation complete | Cached6 pilot NLL is noninferior; prior timing remains provisional. An isolated performance-only two-arm route is ready with 190 source pins checked; reuse earned quality evidence only with valid actual joins. | Same six-update workload and GPUs0–5, 24 CPU/math4, 208 GiB RAM, 2700 s maximum. Dispatch after the short GPU4 screen and all heavy preparation settle. New whole-job cohort omits quality evaluation in both arms; older NLL-inclusive jobs are incompatible. |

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
