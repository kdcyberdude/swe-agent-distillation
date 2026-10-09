# Active optimization plan

Updated: 09 October 2026, 16:38 IST. The four-recipe goal is active.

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
| 1 | Large SFT / layout reuse agent | Qualified isolated cached6 remains 2.52× whole-job rate, +32.38% loop throughput and −16.87% loop board energy, with scoped pilot qualification. All six retained traces recovered: CPU layout preparation takes 23.53–27.56 s within a 43.42–43.49 s update. Prepare reuse of immutable packed-weight layouts. | CPU44, one math thread, 1 GiB source preparation. Check cache lifetime, exact bytes and host residency before a bounded matched screen. Nested timings are not additive or removable-time estimates. Preserve the failed run; exporter regression now passes without rerunning training. |
| 2 | Small SFT / root | Current all-six profile and readout closed; selected losses, gradients, cache and runtime guards pass. GPU1 has 97.64% source attribution and is the last local producer, about 140 ms after GPU4. Target attention layout/replay across both GPU families. | Other ranks fail the original 95% source gate; complete-update critical rank remains unknown. GPU1-only changes soon meet another rank if arrivals stay fixed. Logical collective bytes are not wire bandwidth; the old 2.22% component gain stays parked. |
| 3 | Small GRPO / capacity agent | Genuine TRAIN29 K6 has six zero rewards; retain the original skip. Prepare a query128/recomputation screen on retained BF16 Q/K/V/incoming gradients and matching existing references. Next canonical TRAIN task: #31 fastapi_9425, selected without reading outcomes. | CPU45, one math thread, 2 GiB preparation. Root reviews GPU0 admission. The 7437-token SFT fixture cannot qualify genuine GRPO, all-head reduction or 16k capacity. Four TRAIN29 records exceed the learner's 8192 guard; no truncation or invented updates. |
| 4 | Large GRPO / runtime preparation agent; root admits | CPU test v2 passes the 64-event capture stop and verifies application survival with actual CPU46 affinity. Its 30-second case fails a MainPID identity check; inspect retained receipts before another change. ACTING request/source joins remain held. | CPU42, one math thread, 512 MiB preparation. Both test cgroups are closed. No original episode or GPU call. Native trace still needs ownership, duration-stop and quota evidence; no qualified complete cycle. |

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
- The current large-SFT profile closed C1 at16:22:53 IST after343.73 s; all
  six leases are released. Retained CPU analysis and GRPO preparation are active;
  the next useful GPU screen awaits exact fixture/source/capacity admission.
  Record preparation time separately from active work without a verified gain.
- The retained large-SFT reader completed in 164.30 s with 450 MB peak RSS.
  Its first decision is immutable CPU layout reuse. GPU arithmetic changes follow
  this screen because compute kernels occupy only 6.07–8.09 s of that update.
  These profiled observations do not establish a hardware limit or predicted gain.
- The host restarted between earlier closed jobs and the15:43 IST service
  reconciliation. Preserve the known dispatch gap; uninterrupted work and GPU
  availability during the unobserved interval are unknown.
- Dashboard v6 published and verified: four panels,1525 HTTP evidence/page links,
  refresh15:56:46 IST. Retained unchanged graph-render proof remains scoped;
  no new browser-render claim. Qualified cohorts and rejected points stay separate.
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
