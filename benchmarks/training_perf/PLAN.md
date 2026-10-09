# Active optimization plan

Updated: 09 October 2026, 13:53 IST. The four-recipe goal is active.

## Plan → execute → review

1. Rank work by measured critical-path cost and blocking dependencies. Prioritize
   credible paths to 1.5×–2× whole-job speed; distinguish estimates from gains.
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
| 1 | Large SFT / qualification agent; root reviews | Isolated cached6 pair completed: candidate 337.50 s, matching control 850.28 s, provisional 2.52× whole-job rate. Bind actual source, leases, six updates, gradients/Adam/exports, host isolation and scoped reuse of earned pilot quality. | CPU44/math1, bounded held reader. Same six-update workload on GPUs0–5; both arms omit quality evaluation. Old NLL-inclusive timings are incompatible. Training-loop, time-to-quality and broader qualification are separate. |
| 2 | Small GRPO / preparation agent; root admits | Corrected TRAIN29 attempt0 completed in 90.35 s and independent source/q/grader/reset/cleanup checks pass: eight calls, 2223 actions, actual reward0. Prepare original suffix1–5 without recollecting attempt0. | Released GPU0; completed caps5 CPU/math2, 64 GiB RAM, 30,000 MiB added VRAM, 1320 s outer. Original seed731731/task#29. Actual maxfull9227 exceeds original learner8192 guard: capacity remains blocked even after collection. No K6 variance or learner/speed claim. |
| 3 | Small SFT / preparation agent; root admits | Rank current selected workload's exposed compute, memory, PCIe and dependency costs for structural gains. Prepare the next useful bounded profile from current source composition. | CPU45/math1, 2 GiB. Older AV fusion's 2.22% component gain is parked; it does not compound with the selected pointer AV/compact-backward baseline. No whole-job, energy or bandwidth gain established. |
| 4 | Large GRPO / profiling preparation agent; root admits | Prepare correlated native CPU/CUDA trace on the next already-required ACTING request. Rank same-budget K6 concurrency, dominant SM120 operations and legal tool/SUMMARY overlap from exposed stage costs. | CPU46/math1, 1 GiB source preparation; trace held pending inverse/native import binding/admission, at most64 actions/30 s/256 MiB. Original durability and scheduler remain intact. No qualified complete cycle. |

Completed decisions: KEEP_SIZE storage allocation was rejected after all four
pairs slowed down; original durability is preserved. Stat-based manifest hashing
was rejected after a changed-byte metadata collision. Storage microtasks are
parked. Eliminating all reported completed-request writer counters gives only a
conditional 1.272× failed-episode scenario, not a complete-cycle bound.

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
- The full-six comparison closed at 13:17 IST; its quiet hold is released. The
  GPU0 diagnostic closed at 13:35 IST and released its lease. Current useful work
  is CPU qualification and structural profiling preparation; no next GPU job is
  ready for admission yet. Record this dispatch gap separately from active work
  without a verified gain.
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
