# Active optimization plan

Updated: 10 October 2026, 06:20 IST. **Large SFT only.** Small SFT and both
GRPO recipes are parked at the user's request. Retain their existing evidence.
The original optimization goal remains active.

## Current cycle

| Priority | Work | Decision / verification |
| --- | --- | --- |
| 1 | Attribute the complete final update. | Six-GPU replica32 update6 profile completed C0 in107.195s. All six source/lease/cleanup, phase coverage and host-clock joins pass;1.374GB traces hashed/parsed once. Same-rank interval unions and source correlations closed; timing remains diagnostic. |
| 2 | Repair attention numerical accuracy. | Selected centered rows pass the unchanged1% diagnostic. Full-tile V1 helper-call defect was corrected in immutable V2. Actual V2 exited C1 at the second tile's combined exact-repeat check; the rejected repeat was not retained, so the differing component is unknown. Prepare V3 for that tile only, retaining both results and separating hash diagnostics from floating repeat errors. Existing full-coordinate/row errors and common-forward consistency remain held. |
| 3 | Qualify complete training improvement. | Same-order GPU accumulation complete update1 finished C0 in46.587s queue/41.248s child. All six genuine Adam1 reduced-gradient hashes and global norm exactly match the earned R32 update1; saved-state/finite closure is pending. Productive rank steps10.671–10.690s. CPU12/math2 differs from the prior timing cohort; no controlled speedup or quality promotion. |
| 4 | Measure sustainable hardware limits. | After qualifying a useful implementation, run at least two productive hours and compare actual-shape compute, memory and communication against defensible sustainable bounds. A flat line or100% activity does not establish a limit. |

Backward accounts for83.334% and forward16.195% of the uninstrumented
same-rank critical-step wall totals; optimizer work is0.041%. These include
waits. Rank attention compute/launch, frozen input-VJP, gradient movement,
CPU dispatch and collectives from the new complete-update profile before
choosing the next kernel. Rank3 has1935 inputtokens on a4090 and6.629s attention-backward host time; peers show3.992–5.250s. Its NCCL union is0.073s while peers show9.42–10.06s, consistent with peer waits. Same-order GPU accumulation passes both card operation screens; its complete-update binding and a hardware-aware assignment policy are preparing independently. Do not add costs from different ranks or overlapping
intervals, infer PCIe wire bandwidth from NCCL residence, or call an
unclassified GEMM adapter work.

The fixed placement policy is prepared and CPU-verified: longest three intact
examples per original global batch go to5090 ranks0/1/5. Tokens, targets,
global normalization and Adam schedule are preserved. Gain and per-card fit
are unknown; moving examples across architectures needs a separate numerical
and performance cohort. No training route is enabled yet.

## Current evidence

| Evidence | Result | Qualification |
| --- | --- | --- |
| Current grouped native, matched cached6 pair |120.520s /488.797 input tokens/s /5.3364% useful MFU /137762.559J board energy. Matching control126.108s; throughput+4.636%, energy−10.658%. | Current qualified best in this cohort; scoped earned endpoint pilot. Broader quality and time to equivalent quality unknown. |
| Replica32 original6 |71.695s /821.671 input tokens/s /8.9705% useful MFU /100022.685J board energy. Whole child105.082s /124754.965J; queue109.643s. | Provisional speed; no fresh matched timing control. Six genuine updates, commoninitial220, original batches/reset, all-rank cleanup and terminal/Adam6 finite integrity pass. |
| Fresh saved-terminal pilot | Native controlNLL2.666686599; replicaNLL2.666830569. Delta+0.000143970; repository-bootstrap upper95+0.001957532, both≤0.01. | One fresh endpoint pilot supported; numerical, broader quality, controlled speed and sustained performance held. Zero learner updates in scoring. |
| Centered FP32 selected-row probe | Two exact repeats onGPU1. Centered emittedBF16 relative errors0.167335% /0.173773%, both≤1%. Allocator44.24MB returned to0. | Selected-row accuracy diagnostic only; new manualFP32 logits/P cohort. Whole-coordinate RMS and all remaining gradients unknown. |

The earlier default raw-owner candidate remains rejected: its fresh pilot
exceeded the original0.01-nat margin. The newer pilot does not rewrite that
failure. Do not compound gains from incompatible baselines or promote the
8.9705% candidate to the qualified line.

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
- `research/sft31-current-attention-reference-accuracy-resume-20261010-centered-full-gQ-runtime-independent-readout-v2.json`
- `research/sft31-current-hardware-aware-placement-resume-20261010-policy-v1.json`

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
workload, precision and GPU hierarchy; the goal has no fixed MFU threshold.
Identify every significant delay and its contribution, qualify complete-training
gains, verify **at least two productive hours** without unexplained stalls or
memory growth, and quantify remaining gaps against sustainable compute/memory/
communication bounds. A two-hour six-GPU run costs12GPU-hours; record the
workload, quality decision, horizon and setup/export allowance before admission.
DRAM/PCIe byte rates, root-cut contention, broad quality and hardware limits
remain unresolved. Keep the goal active until its criteria are actually met.

Status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
