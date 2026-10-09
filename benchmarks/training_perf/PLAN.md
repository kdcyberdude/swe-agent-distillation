# Active optimization plan

Updated: 09 October 2026, 20:08 IST. **Focus only on large SFT.**
The original goal remains active; small SFT and both GRPO recipes are parked
at the user's request. Preserve their evidence and prepared experiments.

## Plan → execute → review

1. Rank changes by measured whole-update cost and blocking dependencies.
2. Prepare independent source review, representation design and retained-evidence
   analysis concurrently on bounded CPU resources.
3. Admit a useful bounded experiment with pinned sources, owners and leases.
4. Retain successes and failures; separate numerical, pilot training-quality,
   broader quality and controlled performance qualification.
5. Refresh the quiet local dashboard and revise this plan after decisions.

Root owns GPU admission. Each expensive evaluation must state its decision,
cost and why cheaper evidence is insufficient. Keep running sources stable and
the next useful experiment prepared. Use focused commits for checkpoints.

## Sustained utilization target

Large SFT must demonstrate **useful MFU above 50% for hours**. The initial
milestone is at least two hours of productive training, with every complete
five-minute rolling window above 50% over the full allocated GPU capacity.
Keep the useful FLOP definition, hardware reference, objective and quality
requirements fixed within each comparison. GPU-busy percentage or a short
peak does not qualify. Precision-specific instruction capacity is separate.

The current qualified best is the comparison baseline. Its six original
continuous updates contain 58,910 input / 2,365 supervised tokens, take
124.768 seconds in the training loop and measure **5.1547% useful MFU** against
the nominal dense-BF16 aggregate reference. Child time is 206.069 seconds.
Scoped pilot qualification is reused; fresh NLL, broader quality and time to
equivalent quality remain unknown. Historical 2.558% and fresh-control 1.956%
cohorts stay separate; do not compound their gains.

Screen correctness and short performance first. Before an hours-long milestone,
record the productive workload/horizon, quality decision, exclusive allocation,
sources and setup/export allowance. A two-hour GPUs0–5 window costs 12
GPU-hours. Do not repeat a tiny benchmark merely to fill two hours, or dispatch
a long run while short evidence already predicts failure. Longer qualification
must check clocks, thermals, data stalls, cache/allocator lifetime and quality
drift. Sustained >50% remains unverified; a flat line is not a hardware limit.

BF16 and qualified lower-precision formats are the focus. No new FP64 training
or reference contractions. Preserve useful work rather than increasing reported
utilization through redundant computation. Batch/allocation changes require
honest separate cohorts and equivalent-quality checks.

## Current large-SFT cycle

| Priority | Decision | Evidence / next action |
| --- | --- | --- |
| 1 | Remove repeated frozen-weight transfers and dense FSDP communication without changing gradients. | The current native forward consumes packed weights, but input backward saves and multiplies the original dense BF16 weight. Exact BF16 reconstruction plus the original dense backward multiply passes the retained gate full1024/tail13 regression. V1 cleanup failed at 8,519,680 bytes; V2 proves named cuBLAS workspace release to the unchanged zero baseline. The same historical higher-reference outliers and unknown tail accuracy remain. Integrate a default-off raw-only owner; all410/FSDP/current-update6 joins remain required. |
| 2 | Establish a safe prepared-weight lifetime for the structural route. | One-group retention passes original witnesses/lifecycle (+37.17% operation rate). A subsequent grouped-output gate passes all witnesses and halves full group GEMMs: 12 → 6. Its matched ABBA intervals are 33.829 → 22.143 ms (+52.77% operation rate), including source compilation/hashing in both arms. Integrate the original training gate/up expression and checkpoint-recompute generation guard; no training/MFU promotion yet. |
| 3 | Quantify what >50% requires under the current useful-work definition. | The fixed-work headroom audit requires a mean update below 2.144 seconds, versus 20.795 seconds currently, to exceed 50%: 9.700× useful throughput. Preserve that denominator while removing frozen ownership and redundant group computation; assess batch sizing only as a separate quality cohort. Overlapping trace unions cannot be added as removable time or treated as a physics bound. |
| 4 | Select the next matched training candidate. | Only after representation, gradients, memory lifetime and expected whole-update gain pass their cheap gates. Preserve original continuous Adam updates and assistant-loss objective; measure unprofiled throughput, board energy and appropriate quality before promoting a best. |

Immutable CPU layout reuse is qualified within its declared scope: fresh matched
useful MFU 1.956% → 5.155%, loop energy down 43.4%. It now costs only
33–40 ms per profiled update. Repeating that host-layout work targets a resolved
bottleneck. The source-bound current-cache profile and CPU attribution closed
successfully; profiled updates take 22.724–22.788 seconds. Compute unions are
6.28–10.59 seconds, NCCL unions 11.11–19.27 seconds, and native-preparation GPU
unions 4.98–5.92 seconds. These overlap. NCCL residence includes waits; it is
not wire bandwidth. GPU clock calibration, DRAM/PCIe rates and complete causal
attribution remain unknown.

All 240 prepared groups require 15.400 GiB per rank. Adding them beside the
current dense learner projects about 29.90–29.97 GiB allocated, before staging
and reserve, and exceeds the 22 GiB envelopes on the 4090 ranks. Full packed
residency beside unchanged dense FSDP is held. The structural route must remove
the dense frozen owner as well as preserve its input VJP. Cache lifetime alone
cannot do that. This planning rejection does not prove a hardware limit.

## Resource and evidence rules

- GPUs0–5 only; GPU6 and unrelated services remain excluded. Low utilization
  does not free an owned card. Check the local lease-aware queue at dispatch
  and completion decisions.
- Full six-GPU performance comparisons exclude other GPU experiments and
  substantial CPU/storage work. Root coordinates bounded CPU44/45/46 analyses;
  root and quiet dashboard metadata use CPU47.
- At 20:07:52 IST, after the V2 gate completed, the lease-aware queue reported
  GPUs0–5 free, no running/pending job and
  `no-ready-work`. The next training bindings are being prepared and validated on CPU44/45;
  no eligible GPU experiment is ready yet. This gap does not establish a hardware limit.
- Parked recipes receive no new preparation or dispatch. Their existing results
  and held packets remain available for a later user-directed resumption.
- Keep provisional/rejected points and incompatible baselines separate. Missing
  measurements remain unknown. Board power includes device waits and excludes
  host/PSU energy; report its scope.
- The existing four-panel dashboard remains local and quiet. Reuse receipts,
  refresh after decisions, and never rerun training for dashboard population.
  Do not enable chat telemetry or the GPU notification service.
- Retain pinned historical implementations and failures. Cleanup only within
  the requested scope; remove tests only with preserved meaningful coverage.

Evidence and current status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
