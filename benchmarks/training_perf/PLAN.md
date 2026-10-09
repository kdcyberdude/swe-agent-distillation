# Active optimization plan

Updated: 09 October 2026, 17:35 IST. The four-recipe goal is active.

## Plan → execute → review

1. Rank work by measured critical-path cost and blocking dependencies. Prioritize
   useful compute utilization, GPU memory bandwidth and PCIe communication.
   Faster matching training is the result; do not force a 10× time budget through
   workload or quality changes. Distinguish useful work from device activity.
2. Prepare independent source changes and diagnostics in parallel.
3. Admit a bounded experiment with pinned sources, owners, leases and limits.
4. Retain the result, including failures. Separate numerical checks, pilot
   training quality, broader quality and controlled performance.
5. Refresh the local dashboard and revise this plan at decision boundaries.

Every item must state the decision it resolves. Before longer evaluation, record
its cost and why cheaper retained evidence is insufficient. Keep the next useful
experiment prepared. Source checkpoints and cleanup use focused commits.

## Utilization target

The user chose the current qualified best as the comparison baseline, then
clarified that 10× describes better hardware use and less communication overhead,
not a forced whole-job time target. The earlier tenfold time-budget receipts are
retained historical interpretations; they are superseded as decision criteria.

- Small SFT baseline: 25.13% useful MFU against nominal dense BF16 peak, on the
  matching 48-update workload. Large SFT baseline: 2.558% on original six updates.
  These are useful-work proxies, not measured tensor-instruction utilization.
  Keep their operation counts and measurement scopes fixed when comparing gains.
- Use precision- and GPU-family-appropriate compute references for BF16, FP8 and
  supported FP4. Do not claim that a 10× percentage increase fits every physical
  ceiling. Local masked-work removal preserves the original useful FLOP count.
- GPU memory and PCIe bandwidth remain unknown where bytes and timing have not
  been measured. NCCL residency includes waiting; it is not achieved wire rate.
- Both GRPO recipes still need genuine learner updates and complete-cycle
  measurements. Rollout, prefill/decode, learner capacity and synchronization are
  the priorities; operation measurements cannot establish complete-cycle gains.
- Prioritize measured bottlenecks with substantial resource headroom. Park small
  unrelated gains. Preserve workloads, objectives and quality requirements;
  no new FP64 training or reference GEMMs.

## Current cycle

| Priority | Recipe / owner | Evidence and next action | Decision / limits |
| --- | --- | --- | --- |
| 1 | Large SFT / root; CPU readout agent | Current-control/candidate six-update layout pair closed C0 at17:28:02 IST. Provisional candidate child206.069 s / loop124.768 s; fresh current control415.038 s / loop328.775 s. Cache receipts report all240 immutable layouts, restored methods and cleanup. | Six leases released. Admit bounded retained CPU source/state/isolation readout before promotion. Compare useful MFU, throughput and board energy with separate loop/whole-child scopes. DRAM/PCIe bandwidth remains unmeasured. |
| 2 | Small SFT / root | Current all-six profile and readout closed; selected losses, gradients, cache and runtime guards pass. GPU1 has 97.64% source attribution and is the last local producer, about 140 ms after GPU4. Target attention layout/replay across both GPU families. | Other ranks fail the original 95% source gate; complete-update critical rank remains unknown. GPU1-only changes soon meet another rank if arrivals stay fixed. Logical collective bytes are not wire bandwidth; the old 2.22% component gain stays parked. |
| 3 | Small GRPO / capacity agent after quiet window | Query128 outputs independently checked on CPU: 79 native and 9 candidate coordinate failures; all row checks pass. Keep strict failures, missing source tier and uncertain memory baseline. Genuine TRAIN29 K6 has six zero rewards; retain the original skip. | CPU reader v3 closed C0 in 4.91 s, without GPU rerun. The 7437-token SFT fixture cannot qualify genuine GRPO, all-head reduction or 16k capacity. Learner's 8192 guard stays unchanged; next canonical TRAIN task is #31 fastapi_9425. Prioritize real learner capacity and complete-cycle evidence. |
| 4 | Large GRPO / runtime agent after quiet window | CPU capability v3 passes both event and duration stops, exact process ownership, continuing application and empty cgroups. Next bind this diagnostic to the dominant native actor path. The tenfold roadmap prioritizes prefill/decode/context and actual learner work over writer microtasks. | Actual actor/request/native-library ownership and total trace quota remain held. No original episode or GPU call from the CPU test. No qualified complete cycle or numerical tenfold target yet. |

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
- The current large-SFT layout pair closed C0 at17:28:02 IST after628.19 s;
  all six leases are released. Retained CPU qualification and independent source
  preparation continue. The next small-SFT precision screen needs binary/source
  admission; it resolves BF16/FP8 intermediate precision, not performance.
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
