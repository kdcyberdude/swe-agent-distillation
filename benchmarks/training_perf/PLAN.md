# Active optimization plan

Updated: 09 October 2026, 16:01 IST. The four-recipe goal is active.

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
| 1 | Large SFT / root; dashboard agent | Isolated cached6 performance qualifies: candidate337.50 s/control850.28 s, 2.52× whole-job rate; loop throughput +32.38%, loop board energy −16.87%. Source/lease/update/Adam/export/isolation checks pass with scoped earned pilot reuse. Next measure current exposed gather/layout/host costs before prefetch-aware compressed ownership. | CPU reader C0, 0.94 s/55.5 MB; separate current performance-only cohort, same6 updates/GPUs0–5. Fresh NLL, full numerical, broader quality and earliest quality crossing remain unknown. Stage new dashboard bytes without changing live pinned sources. |
| 2 | Small SFT / readout agent; root admits | Current all-six causal profile completed C0 in27.84 s. Analyze retained traces for exposed compute, memory, communication and CPU gaps before preparing a structural candidate. | CPU45/math1, 2 GiB/180 s reader. Original arithmetic/DDP unchanged; profiled timings cannot become a best. Native collective bytes are logical payload, not wire traffic. Older AV fusion's2.22% component gain stays parked. |
| 3 | Small GRPO / root | Six genuine original TRAIN29 attempts qualify across two actual epochs. All rewards zero; retain original zero-variance skip. Prepare a useful eligible next K6 and learner capacity route before dispatch. | Same initial policy/original seeds/task#29;90.35 s attempt0 and282.15 s suffix remain separate scopes. Four genuine records exceed learner8192; no truncation, learner update or complete-cycle speed claim. |
| 4 | Large GRPO / profiling preparation agent; root admits | Trace v2 source checks pass27 CPU guards. Prepare a minimal profiler-survival/ownership test and actual ACTING body/rendered-prompt join on the original request. | CPU46/math1, 1 GiB source preparation; native trace held, at most64 actions/30 s/256 MiB. Original durability/scheduler preserved. Full profiler reservation23 CPU/146 GiB includes monitor. No qualified complete cycle. |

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
- The current small-SFT profile closed at15:58:50 IST; all six leases are
  released. Retained CPU analysis and large-SFT/GRPO preparation are active;
  the next useful GPU diagnostic awaits those concrete source/runtime decisions.
  Record preparation time separately from active work without a verified gain.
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
