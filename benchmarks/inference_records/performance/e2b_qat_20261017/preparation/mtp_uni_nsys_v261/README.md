# Native MTP2 loaded CUDA diagnostic

V261 completed after the independent V258 closure and V260
conservation audit of the unprofiled V253 screen pass, including actual
native MTP counter activity on all six ranks. The audited V253 screen is
26.06–26.28% useful MFU;
that result does not establish the requested sustained >50% or task accuracy.

The diagnostic preserves V253's original QAT/BF16 target, native MTP2 and
standard verification, verified BF16 assistant, committed-position ledger,
local2D attention, V2/uni/async execution, DP6/API6/B128/P8192/setup8,
actor tools/sampling,32K ceiling and exact initial16K compaction state.
It adds the already exercised five-second process-tree CUDA/graph capture,
read-only Nsight mount and fresh port/state. The existing native-process
supervisor allows serving to continue after capture ends. Capture starts
from the original timer; retained clocks determine its actual interval.

The [preparer](prepare.py) and [admission decision](admission_decision.json)
bound the exclusive GPUs0–5 run to24CPU,
188GiB Docker/208GiB queue RAM,480s warm-up,120s observation and1800s total.
GPU6 is excluded. The earlier V205 profile measures non-speculative execution;
it cannot identify assistant/verification costs in this new path. Native
acceptance counters and small eager witnesses also cannot resolve those costs
under the loaded actor workload.

The V262 CPU closure retains every attempt and raw trace
manifest, uses the corrected V214 interval filter and process-scoped launch
joins, checks independent clock anchors within5ms, and reads committed useful
work over the identical capture interval. V267 executed it after successful
terminal V261. Graph activity contains internal
gaps and does not establish matrix utilization. Profiling can affect the whole
run; comparisons with dynamic unprofiled trajectories are not causal speedups.

The pinned Gemma4 proposer runs all four assistant layers per draft step.
Increasing depth therefore adds work; acceptance alone cannot choose the
fastest depth. The [vLLM MTP guide](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)
uses one draft in its Gemma example and recommends starting small. Google's
[MTP overview](https://ai.google.dev/gemma/docs/mtp/overview) explains target
verification and shared embeddings/activations. These sources motivate the
experiment; they do not qualify this finite-precision runtime's task accuracy.
The existing paired zero-loss accuracy protocol remains unchanged.

The [CPU pre-admission check](pre_admission_CPU.json) validates immutable
assistant/witness bytes, replays the actual prepared Docker argv, verifies
one read-only assistant and one read-only Nsight mount,188GiB/24CPU bounds,
GPUs0–5 only, and binds/closes the fresh port without starting a container.
The GPU recipe pins382 sources/controls. It ran18:57:42–19:11:31UTC and exited0
after828.19s, with actual MTP2/async ledger headers on all six ranks. Retained
campaign clocks place observation at19:08:48–19:10:48UTC. The audited ledger
readout is24.7929–24.8816% useful MFU with zero measured task/context failures.
V267 completed successfully in28.69s, verifying382 source pins,21 hardware
artifacts, all six native MTP counters and1347 attempts in2694 snapshots.
The profile request returned200 and Nsight exited0. The actual capture lasts
5.00012s, starts40.5853s into measurement, and agrees with the independent
campaign clock anchor within610ns. Same-capture useful MFU is22.26–24.86%;
the complete120s sampled prefill/output rates are retained in
[closed_audit.json](closed_audit.json). This is not a causal speed comparison.

One warm-up failure is retained: #76 `fastapi_14605`, lane118 on rank0,
offered32,400 prompt tokens at campaign elapsed378.54s and left insufficient
output room inside32K. The unchanged adaptive controller backed off16K to15K.
This failure remains part of the campaign; zero measured failures does not
make the entire campaign clean or establish task accuracy.

The completed V267 CPU successor ran the unchanged V262 closure first,
then V266's named-kernel inventory over the identical audited capture interval.
It preserves graph spans separately from named kernels, clips all records to
the actual interval and records raw names plus descriptive name groups.
Graph internals and target/draft/verification phase attribution remain outside
that inventory's scope. Its1CPU/4GiB/900s recipe was queued after V261
terminated successfully with a real measurement. The original V262 recipe
and every serving source snapshot remain unchanged. Its26 queue source pins,
worker/log/receipts and31 copied files pass the separate
[V271 retention readback](../../runs_MTP_profile_closure_CPU_v267/closed_audit.json).

The inventory assigns40.16–46.63% of summed named-kernel time to Marlin and
34.27–44.79% to attention. Graph spans remain separate and contain unlabelled
internal work; these percentages are not a whole-run or target/draft phase
breakdown. All current activities join their launch APIs. Pre-API gaps span
30.33–38.29% of the5090 activity intervals and18.92–24.06% on4090; these gaps
do not distinguish CPU work, I/O or dependencies. The measured host uses19.95
cores, peaks at182.00GiB and records34.87% some/6.12% full I/O pressure.
The new projection evidence justifies an operation-only installed Humming
comparison against the unchanged represented-weight FP64 oracle; it does not
admit a serving switch, lane-order repeat, accuracy claim or MFU promotion.

The [V268 synthetic CPU fixture](../kernel_inventory_fixture_CPU_v268.json)
passes historical-record exclusion, edge clipping, overlapping-kernel union
versus sum, separate graph spans and graph-only devices. It invokes no actor,
model or GPU and leaves the26 closure source snapshots unchanged. Synthetic
fixture output is kept separate from the actual V261 evidence.
