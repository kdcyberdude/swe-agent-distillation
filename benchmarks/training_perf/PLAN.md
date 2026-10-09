# Active optimization plan

Updated: 10 October 2026, 03:49 IST. **Large SFT only.** Small SFT and both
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
| 1 | Verify the wider native-order path in a complete update. | Both SM89 and SM120 preserve all Y/gQ/gK/gV pairs/repeats, including hashes. Backward falls414.376→93.403ms locally and729.842→145.899ms globally on SM89;400.908→95.488ms and699.869→140.013ms on SM120. Prepare one raw-only original update1, reusing both earned strict4 controls and observer28. Bind private forward through an owned attention registry entry and restore it on all exits. No whole-training gain is inferred. |
| 2 | Verify arithmetic and gradients before promotion. | Compare strict4/private32 repeats and retained independent FP32 references; inspect significant and zero-row errors. Grouping GQA contributions can change rounding, so the old residency-pair tolerance is diagnostic. Existing absolute-reference failures remain unresolved. No new FP64 reference contractions or retrospective tolerance change. |
| 3 | Recover the raw-owner whole-training gain with quality. | Scoped strict native/raw update1 diagnostics make all28 observed BF16 boundaries, all6 reduced/clipped gradient digests and gradient norm exact. Hold the observer-free original6 packet until favorable strict-backward cost and appropriate numerical evidence. Then qualify genuine continuous Adam updates and fresh common-native terminal pilot, including strict versus default quality. |
| 4 | Remove remaining movement and qualify sustained performance. | Same-order GPU gradient-buffer accumulation has a passing strict operation pair on SM120 but unresolved absolute-reference and SM89 coverage. Local Q/V forward reuse is source-feasible; K uses whole-input geometry, and global attention has no separateV. Rank these against complete-update profiles once the larger dependency is resolved. |

The strict cost profile closed C0 at02:49:03 IST in10.632s. The earlier profile
failed only while reading duplicate CPU/GPU phase annotations; its earned
local-default trace was reused without repeating that GPU operation. Actual
flags and allocator cleanup pass. Profiles are ordered and instrumented;
clock/energy for the reused phase were not saved and remain unknown. These
kernel timings are not a whole-training gain, DRAM/PCIe bandwidth or MFU.
Independent source/lease/trace closure passes.

The private32-head screen closed C0 at03:09:53 IST in10.625s after38 source
checks and root admission: GPU3 SM89, CPU1/thread1, host4GiB, allocator3GiB, board
increment4GiB, worker90s/queue120s, four traces and scalar report below64MiB.
Eight full operations cover strict4/private32 twice for each retained shape.
All repeats are exact, allocator peak2.131GB returned to0. GlobalgK/gV paired
relativeL2 changes1.22645e-5/1.42258e-5; absolute-reference errors remain held.
ActualSM89gQ has18local zero-row failures,22global zero-row failures and6global
nonzero failing rows. The earlierSM120 five-row count is a separate cohort.
The first launch's incorrect base-interpreter failure is retained; corrected
V2 preserves the exact worker/AP and uses the venv path without resolving its
symlink. No training, new reference contractions or FP64 work ran.

The native-order replica screen closed C0 at03:40:21 IST in10.643s. Eight
operations preserve every strict4/private32 pair and repeat; the earlier global
gK/gV grouping regression is removed. Four trace hashes/summaries, all44 source
and admitted-plan pins, actual interpreter/UUID/leases and cleanup pass. Allocator
peak2.131GB returned to0. Native and candidate absolute-reference errors are
identical and remain held. A decorator closure defect was fixed before admission,
with rejected source history and real installed-Torch constructor proof retained.

SM120 closed C0 at03:44:42 IST in10.412s. All50 source/AP pins, four trace
hashes/summaries and cleanup pass; allocator2.131GB returned to0. Its inherited
gQ errors remain19local zero rows and24global zero plus5nonzero rows.

The captured-native CPU row scan closed C0 in0.915s after one945.7MB pass,
with all four complete-file hashes and represented gQ hashes verified. Complete
row IDs are retained: local19zero failures; global24zero and5nonzero failures,
with no threshold-borderline rows. Captured-native and strict gQ hashes differ,
so these are separate output cohorts. Selected global rows[0,21,1298] and
[0,1,989] will receive exact BF16 integer dots and Decimal80/120 softmax/VJP;
precision convergence is diagnostic, not a certified interval or gate waiver.

Prepare the raw-only full-update installer/registry cleanup proof on CPU45 and
selected-reference sources on CPU44 concurrently. GPUs0–5 have no training
owners/leases or pending jobs after the operation screens. No useful GPU job
is admitted during these source/numerical dependencies; the gap does not
establish a hardware limit. Other recipes remain parked.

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
