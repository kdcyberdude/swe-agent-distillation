# Active optimization plan

Updated: 10 October 2026, 08:36 IST. **Large SFT only.** Small SFT and both
GRPO recipes are parked at the user's request. Retain their existing evidence.
The original optimization goal remains active.

The first required milestone is **at least25% sustained useful MFU** on
GPUs0–5 for qualified large SFT, including forward, backward, communication,
optimizer work and productive-loop stalls. Verify at least two productive
hours. Warmup, redundant replay and arithmetic replicas do not count as useful
model FLOPs. This milestone is not achieved by the current12.0937% provisional
candidate; numerical and quality requirements remain in force.

## Current cycle

| Priority | Work | Decision / verification |
| --- | --- | --- |
| 1 | Shard frozen weights and keep activations on GPUs. | Direct gradient return passed both card screens and six genuine updates. The next larger route reduces replicated raw storage from16.47GB/card to2.75GB/card plus one300MB layer buffer, preserving native preparation and input-VJP. OwnerV2 and bindingV2 source reviews pass; actual six-rank chronology supports the observed first-update layer order. WorkerV1 admission found a modified historical prerequisite namespace; V2 fixed that but omitted its truthful quality-description change from the protected comparison. Both failed before GPU dispatch. Prepare a narrow immutable V3 with an untouched prerequisite namespace and exact policy guard, verify admission, then run bounded original warm/reset/Adam1 for combined GPU-activation fit. |
| 2 | Budget a substantial MFU increase. | With unchanged useful work, the required25% milestone needs a25.726s six-update loop versus53.180s for the latest provisional candidate. Further30%/40%/45% targets require21.438/16.079/14.292s. Transfer removal alone does not meet this budget under the predecessor compute coverage. Warmup covered matrix work is2.67× useful work; prioritize replay, frozen input-VJP/layouts and GPU-resident activations together. These are design targets, not measured gains or sustainable hardware limits. |
| 3 | Qualify the new training route. | Direct-GPU-return original6 completed C0:53.180s loop,1107.746 input tokens/s,12.0937% estimated useful MFU. Independent current/archive/runtime closure and one351.104MB saved-state pass pass. All220 full parameters and6×880 local tensors finite;1320 Adam scalars6, nonnegative second moments, terminal equals ordered six shards. All36 reduced gradients/norms, terminal and six optimizer files exactly match retained GPU-accum and replica32. The earned saved-endpoint pilot is reused; numerical, controlled speed, broader quality and sustained qualification remain held. |
| 4 | Resolve arithmetic and sustainable limits. | Native gQ floating repeat fails the unchanged V3 policy:3.006e-6 relative L2,21 coordinate/16 row failures; the other five components repeat exactly. Three centered full-tile coordinate failures and common-forward consistency remain held. After qualifying a useful implementation, run at least two productive hours and compare actual-shape compute, memory and communication against defensible sustainable bounds. |

Backward accounts for83.334% and forward16.195% of the uninstrumented
same-rank critical-step wall totals; optimizer work is0.041%. These include
waits. Rank attention compute/launch, frozen input-VJP, gradient movement,
CPU dispatch and collectives from the new complete-update profile before
choosing the next kernel. Rank3 has1935 inputtokens on a4090 and6.629s attention-backward host time; peers show3.992–5.250s. Its NCCL union is0.073s while peers show9.42–10.06s, consistent with peer waits. Same-order GPU accumulation passes both card operation screens and the original six-update trajectory. A hardware-aware assignment route is CPU-verified but has no admitted GPU worker. Do not add costs from different ranks or overlapping
intervals, infer PCIe wire bandwidth from NCCL residence, or call an
unclassified GEMM adapter work.

The fixed placement policy is prepared and CPU-verified: longest three intact
examples per original global batch go to5090 ranks0/1/5. Tokens, targets,
global normalization and Adam schedule are preserved. Gain and per-card fit
are unknown; moving examples across architectures needs a separate numerical
and performance cohort. Actual current NCCL logs confirm P2P/CUMEM transport,
and FSDP2 has no CPU-offload policy. Explicit attention and activation host
staging is separate. The larger design shards the16.47GB replicated frozen
weights and gathers bounded layers directly over P2P, freeing memory for
GPU-resident saved activations; extra peer traffic and actual fit need checks.
Actual observed layer frontiers agree across all six ranks, while projection
order within each layer differs. Use per-layer gathers. Each backward has700
observed private VJP calls, not an assumed410. Prepared callback chronology
is unknown because the native cache retains a bound-method alias. OwnerV2
enforces the same gather/consumer stream; its actual CUDA lifetime and FSDP
communication joins still need a bounded correctness run. Ordered key-split attention is designed but not implemented, and
changes floating-point accumulation order even with a deterministic reducer.

The next larger replay experiment removes only the nested MLP checkpoint,
retaining the outer decoder-layer checkpoint and its backward layer-entry
protocol. This can avoid an extra MLP replay while retaining intermediates
for one current layer. Source-based memory estimates and actual CUDA fit
must precede performance and quality qualification. Removing the outer
checkpoint would need a different backward entry and buffer-lifetime design.

## Current evidence

| Evidence | Result | Qualification |
| --- | --- | --- |
| Current grouped native, matched cached6 pair |120.520s /488.797 input tokens/s /5.3364% useful MFU /137762.559J board energy. Matching control126.108s; throughput+4.636%, energy−10.658%. | Current qualified best in this cohort; scoped earned endpoint pilot. Broader quality and time to equivalent quality unknown. |
| Replica32 original6 |71.695s /821.671 input tokens/s /8.9705% useful MFU /100022.685J board energy. Whole child105.082s /124754.965J; queue109.643s. | Provisional speed; no fresh matched timing control. Six genuine updates, commoninitial220, original batches/reset, all-rank cleanup and terminal/Adam6 finite integrity pass. |
| GPU accumulation original6 |62.976s /935.432 input tokens/s /10.2125% useful MFU /94591.906J loop board energy. Whole child93.995s /117924.081J; queue98.168s. | Source/runtime/finite closure passed. Existing endpoint pilot reused through byte-identical saved model and optimizer trajectory; no new pilot run. Historical timings do not establish a comparable speed gain. |
| Direct GPU gradient return, both architectures | Eight completed operation calls per card; all16 outputs exact against staged-return control and repeat. Six fewer copy events per profiled call. | Source/archive/lease/cleanup and paired diagnostics pass. Ordered timing, changed CUDA casts and old absolute-reference failures do not establish numerical qualification or a training gain. |
| Direct GPU gradient return, original6 |53.180s /1107.746 input tokens/s /12.0937% useful MFU /90661.831J loop board energy. Whole child81.945s /113644.681J; queue86.701s. | Independent source/runtime/finite closure passed. Earned endpoint pilot reused through exact saved-state and actual scorer-copy joins. No fresh matched speed control, numerical, broader quality or two-hour qualification. |
| Layer-sharded ownerV2 and actual lifecycle inventory | Source guards pass; inventory C0/all336 current and archived pins/all6 original warm-reset-Adam1, strict counts, caps and cleanup close. Admitted scalar records show fw0..59/bw59..0 without inter-layer overlap. A manifest path alias held the first reader; exact byte-identity and metadata-only follow-up resolve it without scalar or GPU reruns. | Supports next source binding for the observed update only. Instrumented timing is diagnostic. Prepared chronology, native internal streams, collective interaction, sharded fit and later batches remain unknown. |
| Fresh saved-terminal pilot | Native controlNLL2.666686599; replicaNLL2.666830569. Delta+0.000143970; repository-bootstrap upper95+0.001957532, both≤0.01. | One fresh endpoint pilot supported; numerical, broader quality, controlled speed and sustained performance held. Zero learner updates in scoring. |
| Centered FP32 selected-row probe | Two exact repeats onGPU1. Centered emittedBF16 relative errors0.167335% /0.173773%, both≤1%. Allocator44.24MB returned to0. | Selected-row accuracy diagnostic only; new manualFP32 logits/P cohort. Whole-coordinate RMS and all remaining gradients unknown. |

The earlier default raw-owner candidate remains rejected: its fresh pilot
exceeded the original0.01-nat margin. The newer pilot does not rewrite that
failure. Do not compound gains from incompatible baselines or promote the
8.9705%,10.2125% or12.0937% candidates to the qualified line.

Retained receipts and source snapshots hold the full investigation history;
this plan tracks the current decisions. Key local evidence:

- `research/sft31-current-grouped-training-binding-resume-20261009-readout-result-v4.json`
- `research/sft31-current-replica-original6-training-resume-20261010-closed-readout-v1.json`
- `research/sft31-current-replica-common-native-pilot-resume-20261010-pilot-reader-result-v2.json`
- `research/sft31-current-attention-reference-accuracy-resume-20261010-centered-row-closed-readout-v1.json`
- `research/sft31-current-replica32-backward-profile-resume-20261010-trace-reader-guide-v1.md`
- `research/sft31-current-attention-native-order-replicas-GPU-accum-resume-20261010-closed-readout-v1.json`
- `research/sft31-current-attention-native-order-replicas-GPU-accum-sm120-resume-20261010-closed-readout-v1.json`
- `research/sft31-current-GPU-accum-full-update1-resume-20261010-actual-root-admission-v1.json`
- `research/sft31-current-GPU-accum-full-update1-resume-20261010-tensor-integrity-v1.json`
- `research/sft31-current-GPU-accum-original6-resume-20261010-runtime-independent-readout-v1.json`
- `research/sft31-current-GPU-accum-original6-resume-20261010-pilot-reuse-decision-v1.json`
- `research/sft31-current-GPU-accum-original6-resume-20261010-provisional-closed-observation-v1.json`
- `research/sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-runtime-independent-readout-v2.json`
- `research/sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-runtime-independent-readout-v3.json`
- `research/sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json`
- `research/sft31-current-hardware-aware-placement-resume-20261010-training-route-v1.md`
- `research/sft31-current-ordered-keysplit-design-resume-20261010-v1.md`
- `research/sft31-current-AutoMegaKernel-paper-resume-20261010-v1.md`
- `research/sft31-current-direct-P2P-hardware-resume-20261010-design-v1.md`
- `research/sft31-current-major-MFU-budget-resume-20261010-v1.md`
- `research/sft31-current-GPU-resident-backward-resume-20261010-closed-readout-v1.json`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-guide-v1.md`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-guide-v2.md`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-runtime-independent-readout-v2.json`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-runtime-reader-guide-v1.md`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-inventory-runtime-binding-support-v2.json`
- `research/sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-independent-preconditions-v1.md`
- `research/sft31-current-GPU-return-original6-resume-20261010-runtime-independent-readout-v1.json`
- `research/sft31-current-GPU-return-original6-resume-20261010-pilot-reuse-decision-v1.json`
- `research/sft31-current-GPU-return-original6-resume-20261010-provisional-closed-observation-v1.json`

## Execution and resources

1. Rank ready experiments by measured complete-update cost and qualification dependencies.
2. Prepare source review and CPU evidence analysis concurrently on disjoint bounded cores.
3. Root checks actual owners/leases, admits pinned jobs and retains bounded receipts.
4. Prepare the next useful job before completion; enqueue only when its allocation and comparison isolation permit it.
5. Refresh the quiet local dashboard and revise this plan after each decision.

Use GPUs0–5 only; GPU6 and unrelated services stay excluded. Low utilization
does not make an owned or leased card available. Full-six performance pairs
reserve all six and exclude competing GPU probes or substantial CPU/storage
contention. A small isolated operation is a separate cohort. Keep imported
sources stable. Preserve controls, represented inputs, failures, caps and cleanup.

GPU availability monitoring stays local and quiet. Do not enable chat telemetry
or the notification service. No training reruns for dashboard data. Current
idle gaps while source/trace/accuracy dependencies resolve are not hardware limits.

Use cheap semantic/finite checks first, representative operation references
next, then short training/pilot qualification. Declare tolerances and evaluation
costs before assessing results. No new FP64 reference contractions. Reuse
unchanged represented references; stop clearly slower candidates early.

## Completion

Maximize sustainable useful complete-training performance for the actual
workload, precision and GPU hierarchy. The user's first required milestone is
at least25% sustained useful MFU; reaching it does not establish a hardware limit.
Identify every significant delay and its contribution, qualify complete-training
gains, verify **at least two productive hours** without unexplained stalls or
memory growth, and quantify remaining gaps against sustainable compute/memory/
communication bounds. A two-hour six-GPU run costs12GPU-hours; record the
workload, quality decision, horizon and setup/export allowance before admission.
DRAM/PCIe byte rates, root-cut contention, broad quality and hardware limits
remain unresolved. Keep the goal active until its criteria are actually met.

Status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
