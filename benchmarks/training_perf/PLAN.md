# Active optimization plan

Updated: 13 October 2026, 03:14 IST. The original six-recipe goal is incomplete.

## Critical path

Establish native rank32 baselines at a combined prompt-plus-generation cap of
32,768 tokens. Keep official Unsloth notebook references, native SWE workloads
and changed G8 pilots in separate cohorts. GRPO qualification requires real
learner updates and complete cycles; throughput alone does not prove convergence.

1. Direct collectives: completed on physical GPUs2–5. The default control used
   host SHM despite CUDA peer flags; PHB eligibility plus disabled SHM passed
   fresh all-rank admission and finalized P2P/CUMEM ring logs. Next: real packed
   column/row forward/backward on this allocation, with the same transport guard
   before large buffers. This qualifies observed ring routes, not all12peer paths.
2. Local D256 attention: short forward/backward checks passed against the same
   represented-input FP32 reference. Original B2/T31488 forward passed on GPU4,
   saving10.99GiB of added peak allocation with matching native output onSM89
   andSM120. Component ratios were~3.71x and~1.15x respectively; whole-model
   speed and training quality are unknown. Original B2 first-prefill model
   integration is now queued. No eight-rollout rerun merely to test capacity.
3. Global D512 attention: native serial-B1 learner still OOMs at full context.
   Scoped prealigned-bias integration is CPU-ready and the short constructor
   passed both architectures. Verify actual module ownership and long memory
   before model admission; online grouped attention remains a separate kernel
   hypothesis requiring forward and all input-gradient qualification.
4. Packed TP: canonical group32 signed-nibble repack and rank32 column/row math
   passed18native/shard numerical sets. Distributed execution, SM120 TinyGEMM,
   full-model tensor parallel binding, optimizer and training quality remain
   unqualified. Preserve FP32 LoRA reductions and logical gradient norm once.

## Resource plan

Root coordinates leases; three default agents own disjoint new files on
CPU43/44/45, one thread and<=2GiB each. Root usesCPU46. No agent installs packages,
changes pinned sources or dispatches GPU jobs. GPU6 is excluded. New outputs use
bounded storage on/alex and the verified read-only copied runtime.

At21:43UTC, the shared queue still reserved GPUs0–5 for the isolated
rl32k-longbench-small-sustained900-calibration-group8-v3 run. This is a lease
snapshot, not continuing authority; check fresh status at admission/completion.
D512 online forward onGPU0 and TP4 packed forward/backward onGPUs2–5 are queued
to run concurrently when compatible leases release. TP4v2 hit a proved8GiB
host-memory OOM before rank receipts; v3 changes only that host limit to16GiB.
A separate prepared large calibrationv4 precedes our all-six originalB2
first-prefill allocation probe in the shared queue. Preserve every running source.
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

- Handoff: research/baseline32k-baseline-first-resume-state-v13.json
- Direct routing: research/baseline32k-TP4-current-fabric-closed-readout-v7.json
- Long local attention: research/baseline32k-large-banded-prefill-long-shape-closed-readout-v2.json
- Shard math: research/baseline32k-TP4-packed-LoRA-operation-closed-readout-v1.json
- Native learner failure: research/baseline32k-foreign-group8-cost-v6-closed-audit-v3.json
- Progress: http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html

History stays in receipts, snapshots and commits. Preserve the original objective
and usage accounting. The goal service still reports its maintenance pause;
automatic goal turns need app resume, while authorized manual work continues.
