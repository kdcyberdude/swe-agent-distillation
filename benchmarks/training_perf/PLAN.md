# Active optimization plan

Updated: 13 October 2026, 08:33 IST. The original six-recipe goal is active and incomplete.

## Critical path

Establish native rank32 baselines at a combined prompt-plus-generation cap of
32,768 tokens. Keep official Unsloth notebook references, native SWE workloads
and changed G8 pilots in separate cohorts. GRPO qualification requires real
learner updates and complete cycles; throughput alone does not prove convergence.

1. Direct collectives: completed on physical GPUs2–5. The default control used
   host SHM despite CUDA peer flags; PHB eligibility plus disabled SHM passed
   fresh all-rank admission and finalized P2P/CUMEM ring logs. Packed column/row
   forward and manual VJPs now passed on all four ranks at real 5376↔21504
   projection dimensions and full token count. Next: the exact GELU-tanh MLP
   block, then a memory-feasible model binding. This qualifies observed ring
   routes, not all peer paths or complete distributed training.
2. Local D256 attention: short forward/backward checks passed against the same
   represented-input FP32 reference. Original B2/T31488 forward passed on GPU4,
   saving10.99GiB of added peak allocation with matching native output onSM89
   andSM120. Component ratios were~3.71x and~1.15x respectively; whole-model
   speed and training quality are unknown. Original B2 integration returned five
   local layers, then OOMed at the first global layer. Preserve this failure.
3. Global D512 attention: native serial-B1 learner still OOMs at full context.
   The prealigned bias still triggered an additional native allocation. Direct
   grouped online forward passed six short cases on SM120. An eight-warp launch
   removed compiler spills. Full B2/Q31488/K32511 forward then passed with
   a 6.29GiB peak and selected-row FP32 agreement on SM120. SM89 and original
   model-mask binding are next. Backward remains unqualified and must not be
   routed through this kernel.
4. Packed TP: canonical group32 signed-nibble repack and rank32 column/row math
   passed local and four-rank numerical sets including SM120 TinyGEMM. Full-model
   tensor parallel binding, optimizer and training quality remain unqualified.
   Preserve FP32 LoRA reductions and logical gradient norm once.
5. Baseline critical path: small calibrated G8 completed six cycles/four verified
   updates and 900 seconds of byte/power measurement. All 35 decoder layers are
   on GPU0. Generation is 35.2% of that window; training-call time outside rollout
   is 63.5%. Core MFU estimates and interpolated minute values cannot qualify
   the sustained milestone. Large G8 still needs a working full learner cycle.
6. Native learner capacity: removing only masked trailing PAD positions passed
   native attention forward/dQ/dK/dV on SM89/SM120, including the window boundary.
   The bounded full-length B1 replay passed native loss/backward with finite
   nonzero gradients and all936 trace events closed. Another owner has started
   the original-sampled G8 pilot with the same trim; its source review passed.
   Reuse that result instead of dispatching a duplicate. No optimizer ran in B1.

## Resource plan

Root coordinates leases; three default agents own disjoint new files on
CPU43/44/45, one thread and<=2GiB each. Root usesCPU46. No agent installs packages,
changes pinned sources or dispatches GPU jobs. GPU6 is excluded. New outputs use
bounded storage on/alex and the verified read-only copied runtime.

This turn closed passing two-card padding numerics, the eight-warp screen,
full-shape online attention on GPU0, real projections on GPUs2–5, and the native
B1 learner replay. The all-six G8 pilot is running. SM89 attention and the sharded
MLP are frozen and queued behind it. Three agents prepare original-model attention
binding, review the baseline, and derive a feasible concurrent model split.
Equal TP3 cannot divide this model's attention heads; TP2 has clean divisibility.
A strictly one-GPU-at-a-time BF16 path has a conditional18.64% all-six MFU ceiling,
so local kernel gains alone cannot meet25%. Actual overlap remains to be profiled.
Admit only frozen sources;
check fresh owners/leases at every admission. No expired keeper is required by
the copied-runtime bridge. Preserve every running source and retained failure.
All-six performance comparisons exclude competing experiments. Low utilization
never releases a reserved card. Keep monitoring local and quiet.

## Qualification and receipts

The original B2 first-prefill native control hit local-attention allocator OOM
before global attention, then exceeded its queue memory guard. A separate G8/B1
pilot returned eight rollouts but its first global-attention learner OOMed; no
update completed, and all rewards had zero variance. A later calibration cohort
failed a stale three-device observer bound while placed across five; the existing
observer fix retains actual CUDA membership and finite gradient checks. The exact
INT4 source has no persistent BF16 dense-base cache; do not delete imagined
caches based on NVML alone. All these failures and exact
consumer terminal evidence are retained. Do not rerun unchanged failed workloads.

BF16 grouped decode passed10cases onSM89 andSM120; compatible H8/Q1/32K host-call
latency fell~46–51x. H32's four-call native control is a different comparison.
Full-model integration needs a source-bound valid-cache-prefix position ledger.
Component gains do not establish whole-recipe MFU, energy or equivalent quality.

After closure, reconcile the exact owned consumer before reading partial outputs,
join source/admission/launch/result receipts, and release finished allocations.
Reuse unchanged references and controls. Arithmetic changes require finite and
forward/backward error checks; similar losses or exact hash differences alone do
not settle correctness. Promote numerical, pilot and broader quality separately.

The25% milestone needs600continuous post-warm-up seconds and all ten one-minute
windows, useful FLOP accounting, communication/waits and the whole workload. No
new whole-recipe25% result is qualified. Missing measurements do not prove a
hardware limit. Dashboard maintenance only uses retained evidence.

## Current evidence

- Current handoff: research/baseline32k-baseline-first-resume-state-v14.json
- Direct routing: research/baseline32k-TP4-current-fabric-closed-readout-v7.json
- Long local attention: research/baseline32k-large-banded-prefill-long-shape-closed-readout-v2.json
- Shard math: research/baseline32k-TP4-packed-LoRA-distributed-operation-closed-readout-v3.json
- Real projections: research/baseline32k-TP4-real-projection-operation-closed-readout-v2.json
- Small baseline: research/baseline32k-small-calibrated-phase-closed-readout-v1.json
- Padding numerics: research/baseline32k-native-tail-trim-attention-closed-readout-v2.json
- Full native learner: research/baseline32k-large-B1-tail-trim-learner-closed-readout-v1.json
- Concurrent model capacity: research/baseline32k-large-TP-SP-PP-memory-plan-v1.json
- Native learner failure: research/baseline32k-foreign-group8-cost-v6-closed-audit-v3.json
- Progress: http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html

History stays in receipts, snapshots and commits. Preserve the original objective
and usage accounting. The goal service reports active; continue the full goal.
