# Active optimization plan

Updated: 10 October 2026, 11:58 IST. **Large SFT only.** Small SFT and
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
| 2 | Accelerate the measured attention bottleneck. | LocalD256 BF16 completed two operations each onGPU0/GPU3 after the full-six leases released.1598 source/archive/runtime/strict/cleanup joins pass. Ypasses the declared precision screen; gradients remain held. Profiled backward19.710/17.539ms is an operation diagnostic, not a training gain. |
| 3 | Resolve accuracy before training integration. | First-position exact-zero dQ fails31/32 rows onGPU0/3;3227/3230 nonzero row failures also remain. A query0-only repair is insufficient. The centered BF16 source passes25 descriptor checks, but its480 matrix products and FP32 cancellation require an actual screen. CPU45 builds the manual operation runner; CPU46 reviews its flag/workspace/restoration contract. Source-only preparation does not authorize GPU dispatch. |
| 4 | Revise the next substantial-gain plan from evidence. | Removing all3.181s of profiled attention backward would still leave6.295s of the9.476s update. Inspect outer-checkpoint replay and its activation-memory budget alongside attention work; the profile is one-rank instrumentation, not an all-rank bound. Stock key-splitS4 increases32CTAs to128; numerical qualification remains held. Keep the decoded-weight cache behind larger costs: measured decode0.145s. |

The six-original-batch integration has closed source/archive, runtime,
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
allowances are1140/1170/1200s. A600s six-GPU interval costs one GPU-hour before
setup/export. No new FP64 contractions or reference training are needed.

The completed65-update interval has59 overlapping seven-update windows lasting
64.002–67.153s with11.235–11.688%MFU. Recorded inter-update boundary gaps total
1.036s (0.171% of the interval); they exclude waits inside updates. All six
board-power series cover the607.346s interval. Full child634.081s and outer
queue640.194s are separate scopes. Missing bandwidth remains unknown.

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

## Qualified and provisional evidence

| Scope | Result | Qualification |
| --- | --- | --- |
| Matching cached6 pair |120.520s /488.797input tokens/s /5.3364% useful MFU /137,762.559J; control126.108s, throughput+4.636%, energy−10.658%. | Current qualified best in its cohort; scoped endpoint pilot. Broader quality/time to equivalent quality unknown. |
| Direct GPU gradient return, original6 |53.180s /1107.746tokens/s /12.0937% useful MFU /90,661.831J. | Source/runtime/finite closure and earned endpoint-pilot reuse pass. No fresh matched timing, numerical, broader or sustained qualification. |
| Inner MLP checkpoint bypass, batch0 Adam1 |8.934s /1072.393tokens/s /11.7028% useful MFU /14,212.628J. | Runtime/finite/cleanup pass; all60methods restored. Short separate cohort, no comparable gain or600s result. |
| V3 all-original-batch integration |55.539s /1060.691tokens/s /11.5800% useful MFU /86,376.392J; full child81.080s /queue86.059s separate. | Source/runtime/finite/cleanup pass. New common-clock cohort; numerical/pilot/controlled speed/broader/sustained qualification held. |
| V3 continuous600 learner |607.346s /1051.053input tokens/s /11.4748% useful MFU /979248.807J,1612.340W;65 genuine updates. | Duration/accounting/source/runtime/finite/cleanup verified;25% target missed. Numerical/pilot/controlled-speed/broader qualification held; repeated-corpus stress cohort. |

Do not compound percentages or promote historical timings across incompatible
cohorts. The earlier raw-owner pilot rejection remains intact. A finite state,
an exact hash or a similar loss alone does not establish numerical accuracy
or preserved training quality.

## Execution and evidence

Root owns allocation/admission and global plan/status/catalog. CPU45 prepares
the manual attention runner; CPU46 reviews it and the replay memory budget;
root usesCPU47.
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
