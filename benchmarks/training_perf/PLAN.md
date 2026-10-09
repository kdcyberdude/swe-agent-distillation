# Active optimization plan

Updated: 09 October 2026, 22:39 IST. **Focus only on large SFT.**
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

## Sustainable hardware performance target

Build a hardware-specialized megakernel training path that maximizes sustainable
useful complete-training performance. **There is no fixed MFU threshold.**
Remove avoidable idle time, duplicate work, bytes and synchronization; overlap
necessary transfers only when dependencies and shared hardware permit.
Compare actual operation shapes and precision with measured sustainable compute
and access-pattern bandwidth bounds. Keep the useful FLOP definition, objective,
GPU allocation and quality requirements fixed within each comparison. GPU-busy
percentage or nominal peak alone does not qualify optimal performance.

The current qualified best has six original continuous updates containing
58,910 input / 2,365 supervised tokens, takes120.520 seconds in the training
loop and measures **5.3364% useful MFU** against the nominal dense-BF16 aggregate
reference. Child time is194.034 seconds. Grouped-output reuse improves loop
throughput4.636% and reduces loop board energy10.658% versus the matching fresh
immutable-CPU-layout control126.108 seconds /5.0999% MFU. The prior qualified
best124.768 seconds /5.1547% is a historical absolute reference; do not compound
its earlier percentages with this new paired gain.
Scoped pilot qualification is reused; fresh NLL, broader quality and time to
equivalent quality remain unknown. Historical 2.558% and fresh-control 1.956%
cohorts stay separate; do not compound their gains.

Screen correctness and short performance first. Before an hours-long milestone,
record the productive workload/horizon, quality decision, exclusive allocation,
sources and setup/export allowance. A two-hour GPUs0–5 window costs 12
GPU-hours. Do not repeat a tiny benchmark merely to fill two hours, or dispatch
a long run while short evidence already predicts failure. Longer qualification
must check clocks, thermals, data stalls, cache/allocator lifetime and quality
drift. At least two productive hours of stable performance without unexplained
stalls or memory growth are required. A flat line is not a hardware limit.

Completion also requires representative profiles of complete forward, backward,
communication and optimizer updates; identified causes and measured contribution
for significant delays; numerically and training-quality qualified complete-job
improvement from the megakernel path; defensible sustainable compute/memory/
communication bounds; and quantified remaining gaps with plausible improvements
tested or ruled out. State workload, precision, implementation assumptions and
allocation for any scoped hardware-limit conclusion. Unknowns remain explicit.

BF16 and qualified lower-precision formats are the focus. No new FP64 training
or reference contractions. Preserve useful work rather than increasing reported
utilization through redundant computation. Batch/allocation changes require
honest separate cohorts and equivalent-quality checks.

## Current large-SFT cycle

| Priority | Decision | Evidence / next action |
| --- | --- | --- |
| 1 | Qualify resident packed-weight ownership, then remove remaining avoidable movement. | The exclusive original6 pair completed: candidate55.062s /11.6804% usefulMFU versus119.858s /5.3659% matching control, +117.680% loop throughput and -35.094% loop board energy. This remains provisional. All six initial220 adapter bytes and geometry match; training allocation20,668,244,992B fits the21GiB4090 envelope. Retained6820 tensor pairs pass finite/zero-initial-LoRA-A/nonnegative-Adam-v/step6 structural checks; native-relative metrics do not numerically or quality qualify it. Score the saved terminal adapters through one common native implementation before promotion. |
| 2 | Retain the qualified grouped-output change and address the larger movement bottleneck. | The operation screen halves full-group GEMMs12→6 and measures +52.77% operation rate. Closed original six-update qualification supports +4.636% loop throughput and -10.658% loop board energy, scoped earned pilot reused. CPU verifier declaration failure is retained; the exact declaration-only adapter passes without rerunning training. The operation gain is not transferred; fresh numerical/NLL, broader quality and long stability remain unknown. |
| 3 | Measure defensible sustainable bounds and identify the next critical path. | Retain nominal BF16 useful MFU as a clearly scoped reference, not the acceptance threshold. After ownership changes, profile complete updates and calibrate actual kernel shapes/precision and required transfer patterns. Quantify dependencies, waits and overlap. Overlapping trace unions cannot be added as removable time or treated as a physics bound. The previous50% headroom calculation is historical evidence only. |
| 4 | Specialize and fuse the measured critical path, then qualify sustained training. | Choose megakernel scheduling/fusion from actual4090/5090 compute, storage and PCIe dependencies after structural bytes are removed. Preserve original continuous Adam updates and assistant-loss objective. Screen operation numerics, then matched complete-training throughput/energy and appropriate quality; reserve two productive hours for a qualified milestone. |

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
- The raw original6 pair closed at21:58:03 IST and complete two-update profile
  closed at22:13:22 IST. All12 traces/companions and original18,793 input /849
  target-token profile scope join actual sources and exclusive leases. Streaming
  CPU45 readout checks one trace per bounded process; first rank0 update1+2
  cover all phases. Its9.14–9.42s updates have4.35–4.57s compute union and
  6.70–8.05s NCCL union, which overlap. NCCL residence is mostly reduce-scatter
  and may include peer waits; it is not a wire-bound conclusion. CPU46 retained
  arrays pass finite/structural gates in12.63s. CPU43 prepares terminal-only
  common-native pilot with no new training; CPU42 aggregates small profiles;
  CPU44 reviews next forward-transfer preparation. GPUs are held for these
  necessary quality/causal dependencies until a useful bounded packet is admitted.
  Preserve prior failed observations and all frozen running/retained sources.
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
