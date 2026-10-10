# Active optimization plan

Updated: 10 October 2026, 11:06 IST. **Large SFT only.** Small SFT and both
GRPO recipes are parked at the user's request. Retain their existing evidence.
The updated optimization goal remains active: profile and improve consistent
FLOP and bandwidth use on this hardware, use direct GPU peer transfers, and
assess MFU, bandwidth and power over ten continuous productive minutes.

The first required milestone is **at least 25% average useful MFU over ten
continuous productive minutes** of large SFT on GPUs 0–5. Include forward,
backward, communication, optimizer work and productive-loop stalls; report
variation across shorter windows as well as the full-window average. Warmup,
redundant replay and arithmetic replicas do not count as useful model FLOPs.
The current 12.0937% provisional result covers only six updates and does not
meet this milestone. Numerical and quality requirements remain in force.
Use the same ten-minute interval for all three hardware measurements. Missing
DRAM or PCIe measurements remain unknown; no hardware-limit claim follows.
The fixed denominator is 1124.1 TFLOP/s for dense BF16 with FP32 accumulation,
confirmed against NVIDIA's Ada and Blackwell specification tables. Use the
dense entries; sparse throughput and FP16 accumulation are different references.

## Current cycle

| Priority | Work | Decision / verification |
| --- | --- | --- |
| 1 | Increase attention parallelism and use BF16 kernels. | Stock key-split screen completed eight operations on each of GPU3/4090 and GPU0/5090. S4 launches128CTAs versus32 for the strict S1 control. Profiled backward GPU union is49.408ms versus103.366ms on4090 and36.712ms versus93.908ms on5090. These are one profiled operation per arm with changing clocks, not a controlled training speedup. Independent source/archive/runtime closure passed on both cards; numerical qualification is held. BF16 V3 completed two operations per card on the same represented inputs. Its actual dtype/strict/cleanup ledgers pass; average relative errors are small but declared coordinate, row and exact-zero-tail gates fail. Keep it provisional and investigate those tails before promotion. |
| 2 | Budget a substantial MFU increase. | For the fixed six-update work, 25% corresponds to 25.726 s versus the latest provisional 53.180 s. This is a planning budget, not the ten-minute milestone test. Transfer removal alone does not meet it under the predecessor compute coverage. Warmup covered matrix work is 2.67× useful work; prioritize checkpoint replay, frozen input VJP/layouts and GPU-resident activations together. Actual sustained gains and hardware bounds remain unverified. |
| 3 | Qualify the new training route. | Direct-GPU-return original6 completed C0:53.180s loop,1107.746 input tokens/s,12.0937% estimated useful MFU. Independent current/archive/runtime closure and one351.104MB saved-state pass pass. All220 full parameters and6×880 local tensors finite;1320 Adam scalars6, nonnegative second moments, terminal equals ordered six shards. All36 reduced gradients/norms, terminal and six optimizer files exactly match retained GPU-accum and replica32. The earned saved-endpoint pilot is reused; numerical, controlled speed, broader quality and sustained qualification remain held. |
| 4 | Resolve arithmetic and sustainable limits. | Native gQ floating repeat fails the unchanged V3 policy:3.006e-6 relative L2,21 coordinate/16 row failures; the other five components repeat exactly. Three centered full-tile coordinate failures and common-forward consistency remain held. Sustained corpus/epoch source preparation passes26checks; the executable all-batch6/600s worker passes75 bounded CPU checks, including actual shared int64 stop/accounting and bracketed board-energy integration. Root source admission and actual queue validation pass with410pins; all-six-original-batch integration completed six genuine updates and terminal exports but C0failed at final rank0 accounting: per-card sum differs from the literalpeak by one ULP. V3 corrects only that guard;16 targeted CPU checks accept the actual card sum and reject a different physical integer. Root418-pin source/API/queue admission passes and the bounded accounting retry is dispatched; successful C0/finite/clock closure is required before600s dispatch. Use600s minimum with all stalls and monotonically increasing Adam steps; report shorter-window variation. |

The current rank2 profile covers one original-batch0 update on a4090 with1847
tokens. Its9.476s complete marker contains7.591s tracked non-NCCL compute,
1.315s NCCL residence and0.528s without a tracked GPU event. Categories overlap.
Attention backward's3.181s includes2.817s nested gradients and0.330s recompute;
frozen input VJP's1.005s includes0.145s decoding. The32-CTA attention launch
has128threads,226registers/thread and67,840bytes shared memory; this is launch
geometry, not achieved occupancy. Layer-gather source ancestry covers1.085s
NCCL residence. Long host synchronize spans mostly overlap GPU work and cannot
be counted as idle time.2.144s compute lacks target-source ancestry. Do not add
nested or cross-rank costs, infer wire bandwidth from NCCL residence, or treat
94.4% tracked GPU busy time as useful MFU. Instrumented timings remain diagnostic.

The stock split-key screen changes backward reduction order. All arms are
finite and restore the original flags, but tiny repeat differences and old
absolute-reference/zero-row failures remain visible. The old paired1e-6 gate
is diagnostic for this arithmetic change; it cannot alone establish an error
or numerical qualification. S8 provides little extra benefit over S4 in this
screen. No ten-minute result or25% sustained MFU has been measured.

The BF16 V1 and V2 setup failures are retained with cleanup receipts. V3
corrects the strict wrapper namespace binding and executes both full operations
on each architecture. Actual BF16 forward/nested backward/incoming-gradient
counts are16/4/4; the original flags and allocator are restored. Profiled
backward GPU union is30.402ms on4090 and37.062ms on5090. The changed forward
and BF16 partial gradients need a new quality cohort. Average component
relative errors are about0.17–0.38%, but localized and exact-zero-row failures
keep the predeclared numerical screen held. No training gain or ten-minute
MFU result follows from these operation timings.

The sustained preparation cycles the six original batches in their original
rank assignment, discards warmup/reset, retains only scalar update rows and one
terminal state, and includes a coordinated stop broadcast in elapsed time.
It defines a new repeated-corpus cohort. The executable integration/sustained worker is frozen and the bounded
six-batch integration ran on exclusive GPUs0–5. All six genuine updates and
state exports finished, but its final peak guard failed before common-clock
and sampled-energy publication. Cleanup passed. Preserve the failed result;
repair the accounting guard and verify actual runtime/count/fit/finite/clock
closure before the separately prepared600s job. Do not infer a sustained result from a longer repeat count.

The current sharded route has passed the original batch0 Adam1 fit and
ownership/cleanup screen on all six cards. It retains2.746GB packed weights
per rank plus a bounded layer frontier and saves activations on GPU. Current
NCCL evidence confirms P2P/CUMEM transport; FSDP2 has no CPU-offload policy.
Current gradient returns remain on GPU. Later batches and a sustained run
still need fit and lifecycle evidence; they cannot inherit a one-update result.

The fixed placement policy is prepared and CPU-verified: longest three intact
examples per original global batch go to5090 ranks0/1/5. Tokens, targets,
global normalization and Adam schedule are preserved. Gain and per-card fit
are unknown; moving examples across architectures needs a separate numerical
and performance cohort. The ordered key-split reducer is still a design.
The executable stock split-key candidate changes floating reduction order
and remains separate from that design.

The nested MLP checkpoint bypass passed the bounded Adam1 screen, retaining
the outer decoder checkpoint and its backward layer-entry protocol. It remains
provisional. Removing the outer checkpoint requires a new backward entry and
buffer-lifetime design plus a complete saved-activation memory budget.

A complementary source analysis found 700 private input VJPs but only 410
distinct weight stems per backward: 290 weights are decoded again for another
token chunk. A bounded current-layer BF16 cache would require at most 1.068 GB
according to the retained layout ledger. The private source/lifetime proof
passes37checks, independently replayed by root. GPU dispatch is held: measured
decoding occupies only0.145s, while attention backward occupies3.181s. Keep the
cache ready for later composition; its tensor correctness and gain are untested.

## Current evidence

| Evidence | Result | Qualification |
| --- | --- | --- |
| Current grouped native, matched cached6 pair |120.520s /488.797 input tokens/s /5.3364% useful MFU /137762.559J board energy. Matching control126.108s; throughput+4.636%, energy−10.658%. | Current qualified best in this cohort; scoped earned endpoint pilot. Broader quality and time to equivalent quality unknown. |
| Replica32 original6 |71.695s /821.671 input tokens/s /8.9705% useful MFU /100022.685J board energy. Whole child105.082s /124754.965J; queue109.643s. | Provisional speed; no fresh matched timing control. Six genuine updates, commoninitial220, original batches/reset, all-rank cleanup and terminal/Adam6 finite integrity pass. |
| GPU accumulation original6 |62.976s /935.432 input tokens/s /10.2125% useful MFU /94591.906J loop board energy. Whole child93.995s /117924.081J; queue98.168s. | Source/runtime/finite closure passed. Existing endpoint pilot reused through byte-identical saved model and optimizer trajectory; no new pilot run. Historical timings do not establish a comparable speed gain. |
| Direct GPU gradient return, both architectures | Eight completed operation calls per card; all16 outputs exact against staged-return control and repeat. Six fewer copy events per profiled call. | Source/archive/lease/cleanup and paired diagnostics pass. Ordered timing, changed CUDA casts and old absolute-reference failures do not establish numerical qualification or a training gain. |
| Direct GPU gradient return, original6 |53.180s /1107.746 input tokens/s /12.0937% useful MFU /90661.831J loop board energy. Whole child81.945s /113644.681J; queue86.701s. | Independent source/runtime/finite closure passed. Earned endpoint pilot reused through exact saved-state and actual scorer-copy joins. No fresh matched speed control, numerical, broader quality or sustained qualification. |
| Sharded weights and GPU activations, original batch0 Adam1 | 9.633 s /994.566 input tokens/s /10.8535% useful MFU /15554.969 J loop board energy. Whole child 36.680 s; queue 41.152 s. | All six runtime, ownership, memory-cap and cleanup checks pass. One 351.104 MB state scan passes finite values, Adam1 and terminal-shard consistency. Short diagnostic in a separate cohort; no sustained result or comparable gain. |
| Inner MLP checkpoint bypass, original batch0 Adam1 | 8.934 s /1072.393 input tokens/s /11.7028% useful MFU /14212.628 J loop board energy, averaging 1590.807 W across six boards. Whole child 36.044 s; queue 40.825 s. | Source, runtime, all60 restored methods and one351.104MB finite Adam1/state correspondence scan pass. Saved-state hashes equal V4 for this update; this alone does not qualify numerical accuracy or training quality. Short separate-cohort screen, no comparable speedup or600s result. |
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
- `research/sft31-current-sharded-MLP-replay-resume-20261010-profile-bottleneck-decision-v1.json`
- `research/sft31-current-sharded-MLP-replay-resume-20261010-profile-trace-reader-result-v3.json`
- `research/sft31-current-attention-keysplit-resume-20261010-readout-decision-v2.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-guide-v1.md`
- `research/sft31-current-MFU-peak-reference-resume-20261010-v1.md`
- `research/sft31-current-attention-BF16-resume-20261010-readout-v3-decision.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-guide-integration-v2.md`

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
at least 25% average useful MFU over ten continuous productive minutes;
reaching it does not establish a hardware limit.
Identify every significant delay and its contribution, qualify complete-training
gains, verify **at least ten continuous productive minutes** with MFU,
bandwidth and power over the same interval, and quantify remaining gaps against
sustainable compute/memory/communication bounds. A ten-minute six-GPU interval
costs one GPU-hour before setup/export; declare the workload, quality decision,
window, measurement overhead and whole-job allowance before admission.
DRAM/PCIe byte rates, root-cut contention, broad quality and hardware limits
remain unresolved. Keep the goal active until its criteria are actually met.

Status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
