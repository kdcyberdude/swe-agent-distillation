# Active optimization plan

Updated: 10 October 2026, 02:59 IST. **Large SFT only.** Small SFT and both
GRPO recipes are parked at the user's request; retain their existing evidence.
The original optimization goal remains active.

## Plan → execute → review

1. Rank candidates by measured complete-update cost and qualification dependencies.
2. Prepare source review and retained-evidence analysis on bounded CPU resources
   while the next useful GPU operation is prepared.
3. Root admits pinned, bounded jobs after checking actual owners and leases.
4. Retain successes and failures; separate repeatability, numerical accuracy,
   pilot training quality, broader quality and controlled performance.
5. Refresh the quiet local dashboard and revise this plan after each decision.

## Current cycle

| Priority | Decision | Verification |
| --- | --- | --- |
| 1 | Restore parallelism in strict attention backward. | Actual RTX4090 profiles show default grids `(31/16,4,1)` versus strict `(1,4,1)`. The same16 backward kernels sum17.27→350.04ms locally and31.67→678.81ms globally. Uncovered host gaps remain similar. Screen private32-head backward on retained localD256/globalD512 T1924 inputs. Original forward stays unchanged; both backward head and repeated-KV limits must increase. |
| 2 | Verify arithmetic and gradients before promotion. | Compare strict4/private32 repeats and retained independent FP32 references; inspect significant and zero-row errors. Grouping GQA contributions can change rounding, so the old residency-pair tolerance is diagnostic. Existing absolute-reference failures remain unresolved. No new FP64 reference contractions or retrospective tolerance change. |
| 3 | Recover the raw-owner whole-training gain with quality. | Scoped strict native/raw update1 diagnostics make all28 observed BF16 boundaries, all6 reduced/clipped gradient digests and gradient norm exact. Hold the observer-free original6 packet until favorable strict-backward cost and appropriate numerical evidence. Then qualify genuine continuous Adam updates and fresh common-native terminal pilot, including strict versus default quality. |
| 4 | Remove remaining movement and qualify sustained performance. | Same-order GPU gradient-buffer accumulation has a passing strict operation pair on SM120 but unresolved absolute-reference and SM89 coverage. Local Q/V forward reuse is source-feasible; K uses whole-input geometry, and global attention has no separateV. Rank these against complete-update profiles once the larger dependency is resolved. |

The strict cost profile closed C0 at02:49:03 IST in10.632s. The earlier profile
failed only while reading duplicate CPU/GPU phase annotations; its earned
local-default trace was reused without repeating that GPU operation. Actual
flags and allocator cleanup pass. Profiles are ordered and instrumented;
clock/energy for the reused phase were not saved and remain unknown. These
kernel timings are not a whole-training gain, DRAM/PCIe bandwidth or MFU.
Independent source/lease/trace closure is in review.

The private32-head screen is default off pending independent source review and
root admission: GPU3 SM89, CPU1/thread1, host4GiB, allocator3GiB, board
increment4GiB, worker90s/queue120s, four traces and scalar report below64MiB.
Eight full operations cover strict4/private32 twice for each retained shape.
No training, new reference contractions or FP64 work. Other cards are free
from training owners/leases but no other useful admitted experiment is ready;
this preparation gap does not establish a hardware limit.

## Qualified and provisional evidence

Current qualified grouped native loop: **120.520s, 488.797 input tokens/s,
5.3364% useful MFU, 137,762.559J board energy**. Whole child time194.034s.
The matching fresh control is126.108s /5.0999% MFU /154,197.427J: throughput
improves4.636%, board energy falls10.658%. Scoped earned pilot is reused;
fresh numerical/NLL, broader quality and time to equivalent quality remain
unknown. Do not compound this pair with historical incompatible baselines.

Rejected default raw-owner candidate:55.062s /11.6804% useful MFU against its
119.858s /5.3659% matching control. Its provisional throughput gain117.680%
is not qualified. Common-native pilot NLL2.674930 versus2.655449 gives
+.019481, bootstrap upper95+.021517, exceeding the original .01 margin.
Strict update1 exactness does not waive that failed terminal pilot.

Instrumented strict update1 costs37.759s native /29.699s raw versus earned
default19.590s /9.840s. Forward remains similar; added backward cost predicts
failure to improve the qualified default best. Do not run a longer strict
trajectory merely to get a quality result while this cost remains unresolved.

## Hardware and resource rules

- GPUs0–5 only; GPU6 and unrelated services stay excluded. Low utilization
  does not make an owned or leased GPU available.
- Full six-GPU performance comparisons reserve GPUs0–5 and exclude competing
  GPU experiments and substantial CPU/storage contention. Direct one-card
  diagnostic results are separate cohorts.
- Keep imported implementation files stable while workers run. Preserve sources,
  represented inputs, failures, controls, caps, leases and cleanup receipts.
- Use the local lease-aware queue at normal dispatch/completion decisions.
  Prepare the next useful bounded job; release finished leases promptly.
  Monitoring stays local and quiet. No chat telemetry or notification service.
- Do not rerun training to populate the dashboard. Missing measurements remain
  unknown; a flat performance line does not prove a hardware limit.
- Preserve user edits and pinned historical sources. Use focused commits;
  remove tests only when meaningful coverage is retained.

## Completion criteria

Maximize sustainable useful complete-training performance for actual operation
shapes, precision and GPU hierarchy. There is no fixed MFU threshold. Remove
avoidable idle time, work, bytes and synchronization; overlap necessary
transfers only where dependencies and shared hardware permit. GPU activity
and nominal peaks alone are insufficient.

Completion requires profiles covering forward, backward, communication and
optimizer updates; identified causes and contributions for significant delays;
numerically and training-quality qualified complete-training improvement;
**at least two productive hours** without unexplained stalls or memory growth;
defensible sustainable compute/bandwidth bounds; and tested or quantified
remaining gaps. A two-hour six-GPU window costs12GPU-hours; record its quality
decision, workload, horizon and setup/export allowance before admission.

Current compute references are short shape calibrations. PCIe P2P capability
and transfer microbenchmarks do not bound actual training transfers; NCCL
residence includes waits. DRAM/PCIe byte rates, root-cut contention, sustained
performance, broader quality and time to equivalent quality remain unresolved.

Status and receipts: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).
