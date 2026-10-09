# Active optimization plan

Updated: 09 October 2026, 18:25 IST. The four-recipe goal is active.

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
| 1 | Large SFT / root | Immutable CPU layout reuse passed the matched source, state, lifecycle and isolation readout with scoped earned pilot reuse. Fresh matched useful MFU1.956%→5.155%, loop energy−43.4%; child206.069 s / loop124.768 s. Current-cache update6 profile and all-six source/clock joins closed C0; one-pass CPU analysis134.37s/188.8MB. | CPU layout is now0.033–0.040s/update; prioritize repeated preparation/transfers and collective representation. Compute6.3–10.6s, NCCL11.1–19.3s overlap within22.8s updates. Direct source coverage remains partial; GPU clock calibration, DRAM/PCIe bandwidth and fresh/broader quality are unknown. Do not compound the gain with the historical2.558% cohort. |
| 2 | Small SFT / root; private-kernel preparation | Private SM120 local attention uses forward64×32/backward32×32 and complete101,376-byte shared-storage guards. Original local513/local1025 inputs, incoming gradients and full references are retained. First GPU1 operation closed C1 in7.76s: the upstream `(out,lse)` return was passed incorrectly to backward. | Prepare a new private version that unwraps Y, retaining v1 failure and all strict forward/shared-KV VJP gates. Admit another110s/120s operation only after source review. Actual7–8k model accuracy and training performance remain unqualified; zero new FP64 reference GEMMs. |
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
- The current large-SFT layout profile closed C0 at17:59:19 IST after209.70 s;
  all six leases are released. CPU44 retained trace analysis and independent
  private-kernel source review continue. At18:14:28 IST the local lease-aware
  queue reported GPUs0–5 free, no pending job and no ready work. This gap is
  preparation/admission time; it is not a hardware limit or an unobserved lease.
- The retained large-SFT reader completed in 164.30 s with 450 MB peak RSS.
  Its first decision is immutable CPU layout reuse. GPU arithmetic changes follow
  this screen because compute kernels occupy only 6.07–8.09 s of that update.
  These profiled observations do not establish a hardware limit or predicted gain.
- The host restarted between earlier closed jobs and the15:43 IST service
  reconciliation. Preserve the known dispatch gap; uninterrupted work and GPU
  availability during the unobserved interval are unknown.
- Dashboard v7 refreshed18:00:45 IST: four panels and1595 HTTP evidence/page links.
  Fresh isolated Chromium verification passed all16 graphs, shared actual time
  spacing, the six-hour view and the new point's evidence interaction. The app
  browser connection was unavailable; the retained proof names its actual scope.
  Qualified cohorts and rejected points stay separate.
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
