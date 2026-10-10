# Active optimization plan

Updated: 10 October 2026, 19:40 IST. **Large SFT only.** Small SFT and
both GRPO recipes remain parked, with their evidence retained. The goal stays
active while profiling and improving useful compute, GPU memory bandwidth,
direct peer communication and power on the actual hardware.

## Required measurement

The first milestone is **at least 25% weighted average useful MFU over at
least 600 continuous productive seconds** on GPUs0–5. Include forward,
backward, communication, optimizer work, control and ordinary stalls. Report
shorter-window variation and gaps alongside the full-window average; do not
require every update to reach25%. Warmup and redundant replay do not count as
useful model FLOPs. Use the same interval for power and measured bandwidth.
Missing DRAM/PCIe/P2P byte rates remain unknown.

Use the fixed dense-BF16, FP32-accumulation reference of **1124.1TFLOP/s**:
three5090 boards at209.5TFLOP/s and three4090 boards at165.2TFLOP/s.
The canonical integer sum is1,124,100,000,000,000FLOP/s. Sparse throughput,
FP16 accumulation and arithmetic replicas are different references. This is
a nominal peak, not proof of a sustainable hardware limit.

## Current cycle

| Priority | Work | Decision / verification |
| --- | --- | --- |
| 1 | Close the continuous current learner. | V3 completed65 genuine Adam updates over607.346s:11.4748% weighted usefulMFU,979248.807J/1612.340W across six boards. Source/archive/runtime/count/fit/clock/cleanup and one351.104MB Adam65/finite-state pass close. The25% target is unmet. Keep this new repeated-corpus stress cohort separate from comparable gains and training quality. |
| 2 | Integrate attention traffic reductions with direct P2P prefetch. | Combined Adam1 closes source/runtime and one finite-state scan; short all-rank UTC union 5.936112 s / 17.6134% MFU remains provisional. The repaired full MLP→P2P→attention→Scope chain now completes original Adam1–6 on GPUs0–5 with exit0. Current/archive source closure passes. Its CPU reader then stopped before finite tensors because the root review omitted inherited lease/state validator providers. Continue from that retained source closure; runtime and one finite terminal scan remain required before the ≥600s run. Earlier startup failures remain retained. |
| 3 | Measure exposed communication before changing dependency edges. | The retained rank2 P2P profile now closes in one corrected 24.599 s CPU pass after the earlier parser timeout. Forward raw issue residence is 0.556412 s, with 0.518008 s overlapping current-layer compute; backward residence is 0.533187 s with no compute overlap. These are instrumented rank2 unions, not a distributed speedup. Exact-size packed-uint8 all-gather controls pass; auto versus forced Simple differs by only 0.044% / 0.017% in median completion time. Keep the protocol unchanged and investigate dependency scheduling. |
| 4 | Reduce checkpoint replay while preserving input VJP and layer lifetime. | Prepare exact-input gate/up base-output reuse: retain one represented BF16 input per layer/chunk, require equality before replay, preserve the native input VJP, and retire only after successful consumers/FSDP joins. Estimated retention11.333GB/rank includes the input witnesses; extra clone/equality/join cost, actual fit and removable MLP time remain unknown. No down-output cache is admitted because checkpoint early-stop can omit its replay. |

The restart's only checkpoint-stat difference is device66308→66307. One
declared-cost 23.265GB scan completed in15.171s and matches the retained
full SHA256 and header exactly. Historical boot evidence stays historical;
fresh launch and lease witnesses remain required. Independent CPU review
caught the first mount preparation copying a ledger's different descriptive
scope into the protected training identity. Preserve that failed source
control; the corrected successor keeps each historical identity separate
and changes only its device field. No GPU job was dispatched for this failure.

Prepare backward raw P2P overlap while the corrected trajectory runs. Reuse
the two buffers and reverse layer order, with proven collective order,
current-layer VJP lifetime, future communication-stream fences and failure
retention. The older instrumented0.533s exposed backward residence cannot
alone explain the required gain. Source-joined native forward1.977s and
input VJP1.006s identify larger compute questions; their overlapping scopes
cannot be added or treated as removable time. Profile the fused composition
before selecting a new contraction or replay-retention milestone.

The earlier GPU-resident-return six-original-batch integration has closed source/archive, runtime,
fit/count/cleanup and one351.104MB finite-state pass. All1320 Adam step scalars
are6, second moments are nonnegative, and the terminal matches the six ordered
parameter shards. Its55.539s common interval measures11.57995% useful MFU,
1060.691input tokens/s and86,376.392J /1555.232W across six boards.
It is a provisional short result in a new clock cohort, with no comparable
baseline or gain. The earlier accounting failure and CPU-reader failures are
retained; their repairs do not change training arithmetic.

The sustained worker cycles the original six batches in their original rank
assignment, discards warmup/reset, retains scalar update rows and one terminal
state, and includes coordinated stop controls in elapsed time. This is a new
repeated-corpus stress cohort. It cannot establish broader production quality.
The bounded600–900s learner uses at most512 genuine updates; rank/child/queue
allowances are940/970/1000s, with a990s controller cap. A600s six-GPU interval costs one GPU-hour before
setup/export. No new FP64 contractions or reference training are needed.

The completed65-update interval has59 overlapping seven-update windows lasting
64.002–67.153s with11.235–11.688%MFU. Recorded inter-update boundary gaps total
1.036s (0.171% of the interval); they exclude waits inside updates. All six
board-power series cover the607.346s interval. Full child634.081s and outer
queue640.194s are separate scopes. Missing bandwidth remains unknown.

For this same represented workload,25% requires2.179 times the current useful
throughput: about2290 input tokens/s or4.289s per average update. This is an
accounting target derived from the65-update receipt, not a projected gain.

## Apply the CMU task/event design

The [29-page lecture study](research/large-SFT-megakernel-CMU-lecture-20261010-v1.md)
maps visually inspected task/event diagrams to our actual training dependencies.
The next cycle starts with the centered learner's retained result/profile:

1. Analyze the retained centered learner's complete update1 profile once,
   correlating actual manual forward/VJP and native training scopes. Source,
   runtime,120FW/60VJP export guard and observer restoration now close.
   Instrumented time stays separate from performance comparisons.
2. Target attention memory traffic and task efficiency. Reuse group-level
   BF16 high/residual packing of dS between dQ and dK. This retained operation
   screen now passes on both GPU types. Next fuse only pointwise dS/packing,
   preserving native softmax/delta reduction and tensor-core products; assess
   row-reduction fusion separately. Verify masks, GQA addition order, zero rows,
   declared error distributions and bounded scratch on both GPU types.
3. Prepare a two-buffer packed-weight P2P pipeline. Replace broad joins only
   with proven producer/consumer events and globally matching collective
   ordering; verify buffer freshness, every consumer and failed-cleanup
   lifetimes. Measure exposed communication and complete update time.
4. Use the resulting profile to choose selective replay/cache changes and
   whether a persistent task scheduler pays for its queues and resource cost.
   Verify useful throughput and energy with controlled allocations, then
   rerun the600s milestone only after a justified implementation milestone.

The serving results are evidence for scheduling mechanisms. Our mixed
SM89/SM120 cards, PCIe links, backward reductions and sharded storage require
their own execution design. The old profile's94.4% tracked busy time shows
why launch-gap removal alone cannot supply the required improvement. Fewer
kernel events also did not give a clear cross-card gain in the global batching
screen. Keep arithmetic, communication and scheduling ablations distinct.

The current centered profile now has a complete7.938797s rank2 update marker:
5.031023s non-NCCL kernel union,1.292320s NCCL union and1.523038s with no tracked
GPU work. Manual attention forward/backward have0.539810/0.556741s idle overlap
and110,360/177,640 correlated GPU events. Raw layer entry has1.071092s NCCL
residence; source-bound prefetch overlaps compute by only0.000534s. These are
single-rank instrumented observations, with nested unions that cannot be added
or converted into a predicted distributed gain.

The current scheduling priority is the measured two-buffer P2P pipeline
combined with earned attention packing. Keep the CUDA-graph contract held
unless the source-correlated profile shows a larger removable launch cost.
Fused dS packing and scoped empty-fill suppression now close their retained
operation accuracy, source/runtime, fit and restoration gates on both card types.
Their diagnostic timings remain separate from controlled gains. The standalone
retainedT1924 packets needed a new variable-length binding for actualT1225–1952
and private owner validation/window contracts; the generic fused learner now
closes that integration with its own source/runtime and finite-state evidence.
The first global CUDA-graph screen now passes onGPU0/GPU3: actual capture,
copy-inclusive replay, all16 retained BF16 numerical screens,936 ordinary
Python matrix calls, eight restored flag regions and cleanup close. Setup costs
0.448/0.262s; peak allocated memory is2.322GB and peak reserved3.938GB.
Eager/replay host costs are19.103/19.199ms and31.263/30.318ms respectively.
These unequal profiler scopes give no controlled gain or large-jump evidence.
A small two-replay/event-joined consumer design is prepared; implementation,
repeatability and the variable/local/late-backward learner binder remain held.

The forward two-buffer P2P implementation now passes its12-gate CPU proof and
independent exact-source review. Its exclusive six-GPU warm/reset/Adam1 job
completed with exit0 at16:00:53IST. The extra packed buffer is300,367,872B/rank;
existing joins remain intact and backward stays synchronous. Independent actual
source/runtime/order closure passes:237 byte checks,118 async gathers and safe
buffer release. The one retained Adam1 finite scanner returned after all checks,
but its2MiB report cap rejected pretty serialization. Keep the execution-return
evidence and failed export; detailed tensor hashes/statistics remain unknown,
without a payload rerun. Async dispatch does not by itself prove physical peer
routing or compute/communication overlap. Ten actual P2P/CUMEM directed channel
edges are observed; the other twenty remain unobserved.

In parallel, the variable-length fused attention implementation passes48 core
and95 binding source checks. Four retained local/global operation jobs onGPU0
andGPU3 completed with exit0; all16 declared precision screens and actual
source/archive/compiler/count/fill cleanup closure pass. The separately prepared
original warm/reset/Adam1 learner passes22 focused source/binding checks and
completed six-GPU exit0 at16:12:50IST. Its producer observer reports17.1158%MFU
over6.108685s; all-rank productive UTC union is6.109885s/17.1125%. Independent
learner source/archive/runtime and one351.104MB finite-state pass now close.
All1320 Adam step scalars are1, moments are nonnegative and the terminal
matches the six ordered parameter shards. This first attention test keeps
synchronous raw P2P so its effect remains identifiable. Both new candidates'
six-rank gradient hashes/norms match the earlier centered Adam1, a metadata
preservation diagnostic with no absolute-gradient or quality promotion.

The rank2/update1 profile capture, source/runtime closure and corrected
one-pass attribution now close. Its 7.789037 s instrumented update has
5.367521 s compute union, 1.107489 s NCCL union and 1.739777 s with no
tracked GPU work. Native forward remains material at 1.977098 s in its
direct-source union. The current fused composition needs its own profile;
the older P2-only attention/fill counts cannot quantify its remaining cost.
See the [source-correlated interpretation](research/large-SFT-CMU-P2P-profile-interpretation-20261010-v1.md).
See the [current CMU application](research/large-SFT-megakernel-CMU-application-update-20261010-v2.md).
Longer matched and600s measurements follow a meaningful implementation gain.
The25% average over600s milestone remains unmet; active work has no new
verified comparable gain yet.

Read-only CUDA driver queries report peer access on all30 directed training-GPU
pairs, but neither full nor partial native peer-atomic support on any pair.
Direct peer data movement is available; a shared remote atomic task queue cannot
assume capabilities the driver does not advertise. Use local device queues and
explicitly ordered peer completion/visibility edges. These property queries
created no contexts or GPU work and did not test actual remote atomics or
cross-device visibility. The six boards have170/170/128/128/128/170SMs; that
resource count alone does not establish achieved occupancy or useful MFU.

## Measured bottleneck and held candidates

The retained rank2/4090 profile covers one1847-token batch0 update. Its9.476s
complete marker contains7.591s tracked compute,1.315s NCCL residence and0.528s
without a tracked GPU event; categories overlap. Attention backward's3.181s
contains2.817s nested gradients and0.330s recompute. Frozen input VJP's1.005s
contains0.145s decoding. The attention launch uses32CTAs,128threads,
226registers/thread and67,840B shared memory; achieved occupancy is unknown.
Most long host synchronizations overlap GPU work. Do not count94.4% tracked
GPU busy time as useful MFU or infer wire bandwidth from NCCL residence.

Global BF16 profiled backward GPU union is30.402ms on4090 and37.062ms on5090;
stockFP32 key-splitS4 is49.408/36.712ms versus S1 103.366/93.908ms.
These are instrumented operation diagnostics with historical controls and
changing clocks. They do not establish a controlled training speedup.
Mean BF16 relative errors around0.17–0.38% conceal failing localized tails.
Stock efficient backward already accumulates inFP32; intermediate scalar-type
casts and common-forward/delta consistency need attention. EnablingFP32
accumulation alone does not resolve those tails. Do not relax declared gates.

The sharded route retains2.746GB packed weights/rank and a bounded layer
frontier, saves activations onGPU and returns gradients onGPU. Actual NCCL
P2P/CUMEM joins and no FSDP CPU offload are retained. The inner MLP checkpoint
bypass preserves the outer decoder checkpoint/backward layer-entry protocol.
Removing that outer checkpoint needs a new activation-memory and lifetime
budget. The1.068GB current-layer decoded-weight cache remains prepared and
CPU-verified, with GPU dispatch held behind the larger measured bottleneck.

The centered local operation retains FP32 probabilities and cancellation,
uses high/residual BF16 tensor-core products with FP32 outputs, and preserves
analytic one-key zeros. Its ideal-attention VJP is approximate for the rounded
forward program, so a passing retained-input screen does not establish learner
quality. Hundreds of launches and additional dense arithmetic still cost time;
only the original useful model FLOPs count toward MFU.

Current operation profiles show hundreds of float fills. Installed Torch2.13
has deterministic empty-buffer initialization enabled by default; the private
manual scope sets deterministic algorithms true. A source audit proposes
disabling only this initialization inside fully writing manual operations,
preserving explicit gradient zeros, arithmetic and incoming flag restoration.
The actual fill cause/removable fraction is unknown. Capture its unchanged
setting in the current profile before an isolated, source-proven ablation.

The replay feasibility audit uses the actual ten-minute token maxima and recorded
allocator peaks. Nominal 4090 memory margins do not prove live allocation fit.
Caching must keep fresh input-gradient contexts, private GPU copies, equivalent
replay inputs and successful final-layer joins. Each stored value and replay copy
adds traffic. The source packet has no live installer or GPU worker yet.

NCCL transport evidence supports direct device P2P/CUMEM. A kernel name ending
in RING_LL does not establish the executed work protocol because device function
dispatch can differ. Link byte rates require actual work/payload and transport
evidence; NCCL residence time is not a wire-bandwidth measurement.

## Qualified and provisional evidence

| Scope | Result | Qualification |
| --- | --- | --- |
| Matching cached6 pair |120.520s /488.797input tokens/s /5.3364% useful MFU /137,762.559J; control126.108s, throughput+4.636%, energy−10.658%. | Current qualified best in its cohort; scoped endpoint pilot. Broader quality/time to equivalent quality unknown. |
| Direct GPU gradient return, original6 |53.180s /1107.746tokens/s /12.0937% useful MFU /90,661.831J. | Source/runtime/finite closure and earned endpoint-pilot reuse pass. No fresh matched timing, numerical, broader or sustained qualification. |
| Inner MLP checkpoint bypass, batch0 Adam1 |8.934s /1072.393tokens/s /11.7028% useful MFU /14,212.628J. | Runtime/finite/cleanup pass; all60methods restored. Short separate cohort, no comparable gain or600s result. |
| Centered BF16 attention, batch0 Adam1 |6.549684s all-rank productive UTC union /1462.819input tokens/s /15.9634% useful MFU. Producer max-rank NVML interval6.549193s reports12,100.26J across slightly different per-rank endpoints; full child32.398s and queue37.946s separate. | Source/archive/runtime/fit/count/finite-state/cleanup pass. Numerical/pilot/broader qualification unknown; separate provisional cohort, no matched gain or600s result. Energy has no exact common-boundary coverage claim. |
| Centered BF16 attention, original6 Adam1–6 |40.695033s all-rank productive UTC union /1447.597input tokens/s /15.80394% useful MFU. Producer max-rank NVML interval40.694787s reports74,895.113J across differing endpoints; child65.468s /queue69.932s separate. | Source/archive/runtime/count/fit/cleanup pass; Adam6 values and numerical/pilot/broader quality unknown. Separate provisional cohort, no comparable gain or600s result. |
| V3 all-original-batch integration |55.539s /1060.691tokens/s /11.5800% useful MFU /86,376.392J; full child81.080s /queue86.059s separate. | Source/runtime/finite/cleanup pass. New common-clock cohort; numerical/pilot/controlled speed/broader/sustained qualification held. |
| V3 continuous600 learner |607.346s /1051.053input tokens/s /11.4748% useful MFU /979248.807J,1612.340W;65 genuine updates. | Duration/accounting/source/runtime/finite/cleanup verified;25% target missed. Numerical/pilot/controlled-speed/broader qualification held; repeated-corpus stress cohort. |

Do not compound percentages or promote historical timings across incompatible
cohorts. The earlier raw-owner pilot rejection remains intact. A finite state,
an exact hash or a similar loss alone does not establish numerical accuracy
or preserved training quality.

## Execution and evidence

Root owns allocation/admission and global plan/status/catalog onCPU47. CPU45
prepares fused pointwise packing after successful local/global reusable-pack
screens; CPU46 prepares a bounded source-correlated profile of the current
centered learner. All GPU dispatch remains root coordinated.
GPU6 and unrelated services stay excluded. Low utilization does not make an
owned or leased GPU available. Full-six measurements exclude other probes and
substantial host/storage contention. Keep imported/pinned running files stable.
Prepare the next bounded useful experiment before completion, release leases
promptly and analyze retained results onCPU alongside eligible isolated probes.

Refresh the local dashboard after completed experiments/qualification decisions,
with heavy refresh deferred during controlled comparisons. Monitoring remains
quiet; never enable chat GPU telemetry. Do not rerun training for dashboard data.

Current source/readout guides and receipts:

- `research/sft31-current-ten-minute-sustained-resume-20261010-guide-integration-v3.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-closed-observation-decision-v3.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-readout-guide-v3.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-closed-observation-sustained-v1.md`
- `research/sft31-current-ten-minute-sustained-resume-20261010-root-ten-minute-milestone-decision-v1.json`
- `research/sft31-current-attention-BF16-local-resume-20261010-guide-v1.md`
- `research/sft31-current-attention-BF16-local-resume-20261010-readout-decision-v1.md`
- `research/sft31-current-attention-centered-BF16-resume-20261010-guide-v1.md`
- `research/sft31-current-attention-centered-BF16-resume-20261010-dispatch-holds-v1.md`
- `research/sft31-current-attention-centered-BF16-resume-20261010-runtime-guide-v1.md`
- `research/sft31-current-attention-centered-BF16-global-resume-20261010-runtime-guide-v1.md`
- `research/sft31-current-attention-centered-BF16-global-resume-20261010-readout-decision-v1.md`
- `research/sft31-current-attention-centered-BF16-batched-KV-global-resume-20261010-readout-decision-v1.md`
- `research/sft31-current-attention-centered-BF16-training-resume-20261010-guide-short-v1.md`
- `research/large-SFT-megakernel-CMU-lecture-20261010-v1.md`
- `research/sft31-current-outer-replay-memory-feasibility-resume-20261010-v1.md`
- `research/sft31-current-MLP-base-output-cache-resume-20261010-guide-v1.md`
- `research/sft31-current-NCCL-byte-accounting-resume-20261010-v1.md`
- `research/sft31-current-centered-BF16-independent-design-resume-20261010-v1.md`
- `research/sft31-current-attention-BF16-resume-20261010-readout-v3-decision.md`
- `research/sft31-current-attention-BF16-resume-20261010-readout-v3-tail-source-decision-v1.md`
- `research/sft31-current-sharded-MLP-replay-resume-20261010-profile-bottleneck-decision-v1.json`
- `research/sft31-current-attention-keysplit-resume-20261010-readout-decision-v2.md`
- `research/sft31-current-MFU-peak-reference-resume-20261010-v1.md`

Existing receipts and immutable snapshots retain the investigation history.
Status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).

## Completion

Verify the25%/600s milestone and preserve numerical/training quality, then
quantify remaining gaps against sustainable compute, memory and communication
bounds. DRAM/PCIe rates, root-cut contention, broader quality and hardware
limits remain unresolved. A flat line or this dashboard does not prove a
hardware ceiling. Keep the goal active until its criteria are actually met.
