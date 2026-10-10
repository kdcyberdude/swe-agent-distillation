# Active optimization plan

Updated: 11 October 2026, 05:08 IST. Large SFT and both GRPO inference
tracks are active. Small SFT remains parked. The original goal is incomplete.
Keep this plan short; immutable receipts retain previous attempts and failures.

## Required outcome

Large SFT must sustain **at least 25% useful MFU for 600 productive seconds**
on exclusive GPUs 0–5, with genuine Adam updates and preserved training quality.
Include backward, communication, optimizer, checks and ordinary stalls. Continue
toward hours of consistent training after this milestone. Frozen weights and
productive transfers stay on GPUs through direct P2P; GPU 6 remains excluded.

Useful MFU uses original useful model FLOPs divided by elapsed time and the fixed
**1124.1 TFLOP/s dense BF16, FP32-accumulation reference**: three 5090s at 209.5
and three 4090s at 165.2. Replay, packing and communication do not enlarge the
numerator. GPU busy time is not MFU; this reference is not an attainable ceiling.

GRPO needs faster original inference and genuine learner updates, with matched
objectives, requests, samplers and quality. The asserted 70% inference share is
currently unknown. Both recipes have **no qualified complete-cycle result yet**.
Component improvements do not establish whole-cycle gains.

## Current evidence

| Scope | Measurement | Qualification |
| --- | --- | --- |
| Placement + exact-input replay, sustained large SFT | **111 Adam updates / 600.537 s / 19.796% MFU / 1813.302 input tokens/s**; same-interval six-board **2023.680 W / 1,215,293.854 J**. 100 update-aligned windows of at least 60 s span 19.512–20.055%. Whole child 635.489 s; queue 641.946 s. | Source/archive/runtime/672 placement rows and exactly one 351,104,240 B finite-state pass verified. Duration/accounting verified; numerical, pilot, broader quality and comparable gain held. 25% unmet. |
| Placement + replay, short large SFT | 6 updates / 32.052 s / 20.066% MFU / 1953.198 W. | Closed source/runtime/finite; short provisional result in its own cohort. |
| Previous sustained large SFT | 97 updates / 600.220 s / 17.318% MFU / 1991.835 W. | Closed source/runtime/finite; separate reduction/workload cohort and quality holds. |
| Qualified cached6 large SFT | 5.3364% MFU / 488.797 input tokens/s; 4.636% comparable throughput gain. | Scoped pilot-qualified best in its own cohort. Do not compound with sustained candidates. |
| Small-GRPO registered graph operation | Packed LoRA expansion with current FP32 scratch: 26.0384 → 8.67392 µs, **3.002×**. Conditional BF16 scratch: 3.972×. | Six represented-input numerical cases pass; 12/12 timing pairs favor each case. Actual actor/request/graph/cleanup pass: native 408 tokens / 6.208 s, candidate 340 / 5.424 s; different completions, no verified gain. Complete-cycle remains unknown. |
| Small-GRPO native decode profile | 16 recorded model calls; **109.717 ms device union** in a **192.423 ms captured envelope**. LoRA expansion is 20.485% of GPU duration sum; GEMV families 45.131%. | One trace read/hash and original request/sampler/graph/cleanup closure verified. Captured gaps are 82.706 ms; cause unknown. Host durations are separate. Profiled throughput, whole-request shares, MFU, bandwidth and cycle gains remain unqualified. |
| Small-GRPO fused B1 GEMV/LoRA operation | Six native-shaped cases × two fixtures: **1.147–3.298× hot**, **1.046–2.021× flush-stress** median operation ratios. | All 12 represented-input numerical cases pass predeclared bounds. These exclude shrink/packing and use synthetic operands. Individual timing pairs vary. Actual actor, physical bandwidth, MFU, energy and complete-cycle gains remain unknown. |
| Large-GRPO original startup | Third attempt loaded the model and exported selected-layer native Marlin weight metadata. The parent reader then failed on access-time comparison; its Python build lacked the PIDFD cleanup API. | All three failures retained. Actual startup witness recovered with original binding/owner gates; original owned cleanup verified under system Python and lease released. No M1/HTTP/fit or speedup claim. Fourth attempt failed on early HTTP request and diagnostic compiler globals; exact-owner PIDFD escalation and original lease cleanup verified. |

Physical DRAM, PCIe and P2P bandwidth in the sustained interval remain unknown.
Board energy excludes CPU, RAM and PSU losses. Finite saved states do not prove
correct gradients; similar loss or differing hashes alone do not decide accuracy.

## Execute, assess, revise

| Priority / owner | Next bounded decision | Verification |
| --- | --- | --- |
| Large SFT / CPU 44 capture; root allocation | Prepare common-checkpoint warm/reset/Adam1 numerical comparison with example-aligned, pre-reduction LoRA gradients. Prioritize last-rank compute, replay and work distribution for the remaining MFU gap. | Same six examples have different rank permutations; align by example identity. Capture before gradient copy/cast and retain actual dtype/divide/rank-order descriptors. Declare tolerances before numerical evaluation. At 19.796%, 25% conditionally needs 1.263× throughput; this is not a predicted gain. |
| Small GRPO / CPU 44 actor binding; root allocation | Integrate the screened B1 BF16 GEMV/LoRA kernel into eligible native graph paths. Include native shrink, active-slot selection and current-policy packing; preserve M>1 fallback and rounding boundaries. | Preserve original 127-source actor plan. Retain actual operands for numerical checks and use matched unprofiled actor timings before promotion; captured gaps still need causal profiling. |
| Large GRPO / CPU 43 M1 capture; root allocation | Add diagnostic graph copies of actual selected-layer M1 input/output without changing native arithmetic. Correct compiler-visible capture module binding and wait for owned HTTP readiness before the single original request; run a cheap CPU Dynamo regression first. | Reuse earned checkpoint/native-library identities and actual resident metadata. Preserve original model/resource/owner predicates. Native serving already retains Marlin weights and merges gate/up. Target exposed Marlin → activation → down cost; historical learner M1024 is incompatible. |

The compiler fix passed a real CPU outer-module regression and native serving
startup. The fifth large capture attempt failed on a readiness owner-field join;
root recovery also failed before any POST, and exact-owned cleanup released the
lease. The SFT numerical control stopped before CUDA because its queue omitted
the original cuBLAS workspace environment. Both corrections use fresh dispatch
identities; no failed diagnostic is promoted as a speedup.

The CMU megakernel lecture supplies dependency scheduling and fusion mechanisms,
not measurements of our mixed SM89/SM120 PCIe system. Separate input-ready from
storage-retired events, preserve full reduction fan-in and efficient tensor-core
tiles, and prove scheduler progress before persistent fusion. All 30 P2P pairs
are available, but native peer atomics are not advertised; do not assume a remote
atomic work queue. Communication alone cannot explain the remaining target gap.

## Resources, cleanup and dashboard

Root checks owners and leases before admission. Owned cards remain unavailable
at 0% utilization. Reserve GPUs 0–5 for controlled training comparisons; inference
probes are isolated and serialize GPU 0. CPU agents 43–45, root readout 46 and
coordination 47. Keep running sources pinned; prepare the next useful bounded job
before the current one ends, and release allocations after terminal verification.

The startup disk guard was met by archiving 24 inactive historical trace tensors
to `/alex`, verifying source and destination hashes before replacing payload
paths with links. All 39,691,994,688 B and original metadata/receipts are preserved;
all 24 HTTP evidence links pass. Future canonical readers need the new archive
identity receipt. Current model, worker, control and optimizer files were untouched.

Refresh the minimal four-card IST dashboard from retained evidence after results
and qualification decisions. Separate cohorts, provisional points and qualified
steps; keep missing bandwidth and complete-cycle evidence unknown. Updates stay
local and quiet. Do not enable chat telemetry, repeat training for charts, or
declare a hardware limit from a flat line. Commit only owned changes.

[Latest sustained result](research/sft31-placement-replay-sustained-observation-resume-20261011-closed-observation-v1.json),
[window variation](research/sft31-placement-replay-sustained-observation-resume-20261011-interval-variation-v1.json),
[next numerical screen](research/sft31-placement-replay-numerical-next-resume-20261011-plan-v1.md),
[small actor preparation](research/e2b-grpo-private-expand-actor-resume-20261011-preparation-v1.json),
[native decode profile](../results/training_perf/gpu_queue/jobs/e2b_grpo_current_native_graph_profile_original_request_resume_20261011_gpu0_v1/worker/profile-runtime.json),
[native trace readout](research/e2b-grpo-native-graph-profile-correlation-fix-resume-20261011-actual-report-v2.json),
[large startup and cleanup readout](research/grpo31-root-bounded-startup-resume-20261011-closed-readout-v3.json),
[lossless archive](research/training-disk-archive-root-resume-20261011-result-v1.json).
