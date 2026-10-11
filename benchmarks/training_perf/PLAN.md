# Active optimization plan

Updated: 11 October 2026, 06:56 IST. Large SFT and both GRPO inference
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
| Small-GRPO fused B1 GEMV/LoRA operation | Six native-shaped cases × two fixtures: **1.147–3.298× hot**, **1.046–2.021× flush-stress** median operation ratios. | All 12 synthetic numerical cases pass; shrink/packing excluded. Actual graph replay checks now pass **75 projections**, zero bound outliers, maximum bound ratio **0.6221**. Original native shrink/current-B GPU packing and routing are preserved. |
| Small-GRPO fused actor diagnostic | Native **408 tokens / 6.422 s**, candidate **337 / 5.670 s**; both arms cleanly terminated. | Observer copies/ordinals are included; different completions. No comparable actor gain, quality or cycle promotion. |
| Small-GRPO fused actor without operand observers | Native **340 tokens / 5.480 s / 62.048 output tokens/s**, candidate **337 / 5.586 s / 60.329 output tokens/s**. | Original request/head/q/RNG/commit/graph and cleanup checks pass; earlier numerical prerequisite reused. Candidate throughput is lower in this pair; different completions, single request and remaining observers prevent a qualified performance comparison. Do not promote or repeat merely to seek a favorable result. |
| Large-GRPO original M1 snapshot | Actual first ACTING request exported four selected-layer BF16 operands: **150,528 represented bytes / 161,662 B file**. | Parent export-reference check failed; original failure and cleanup retained. Offline exact metadata recovery and one independent payload read/hash pass; all operands finite. HTTP response content was not retained. No GEMM numerical, actor or cycle gain. |
| Small-GRPO matched passive eager pair | Serial **810 tokens / 37.122 s**, concurrent **834 / 21.156 s**, with **392** simultaneous committed decode calls. | Both exact original request/source/head/nonzero adapter/native commit/prerequisite/interval/cleanup closures pass. Descriptive actor API interval ratio **1.755×**; completion lengths differ. Whole cycle, equivalent quality, energy, bandwidth and MFU remain unknown. |
| Large-SFT first-local capture readout | One independent **466,570,448 B** pass; all **40** components finite. First shared-X/A LoRA Z differs at one coordinate by **7.63e-6**; layer0 base-output relative L2 differs by **7.68e-5**. Incoming layer1 q gradient differs by **1.642 relative L2**. | Diagnostics only. Small forward differences do not prove the cause of large downstream gradient changes; prepare same-input FP32 references before promotion. |
| Large-SFT numerical capture pair | Both original reset/Adam1 arms succeeded: **220 gradients × 6 ranks per arm**. | Metadata and one independent **1,052,179,200 B** payload pass verify headers/SHA/finite gradients. The two examples staying on the same GPU architecture are exact; examples moving across architectures have substantial B-gradient differences (component relative L2 up to 1.622). This comparison lacks an absolute reference; numerical and quality promotion remain held pending localization. |

Physical DRAM, PCIe and P2P bandwidth in the sustained interval remain unknown.
Board energy excludes CPU, RAM and PSU losses. Finite saved states do not prove
correct gradients; similar loss or differing hashes alone do not decide accuracy.

The current small actor checks clone and hash full FP32 vocabulary rows on the
CPU several times per token, recompute selected log-probabilities and synchronize
scalars. These are diagnostic costs. Their contribution to the measured gaps is
unknown. Native original concurrency now passes:393/441 committed tokens and392 actual two-row decode calls; matching passive serial/concurrent API timings are independently closed. Retain compact GPU-side checks
until a quiescent export, or measure a source-verified passive observer arm.
Keep required selected-token probabilities for GRPO; remove full-vocabulary host
copies from the eventual performance path. Compare matching observer scopes.

## Execute, assess, revise

| Priority / owner | Next bounded decision | Verification |
| --- | --- | --- |
| Large SFT / CPU 44 observer; root CPU 46 arrays/allocation | Capture the first local forward/VJP divergence for original example 4, layers 0/1 q/v, using native hooks. Build same-input operation references before numerical promotion. | Existing one-pass gradient diagnosis retained. Bound capture to X, base output, LoRA Z and immediate incoming B gradient, after quiescent export. A final BF16 rounding lemma cannot bound changed upstream contractions. At 19.796%, 25% conditionally needs 1.263× throughput; no predicted gain. |
| Small GRPO / CPU 45 native M2; root allocation | Carry verified passive concurrency into original complete-cycle and graph paths. The matching passive pair is closed; native concurrency yielded392 simultaneous decode calls. Prepare current-boot original K6 tools/grading/learner/reload admission and a production graph concurrency successor. | Original diagnostic source/q/RNG/terminal/cleanup independently pass. Require explicit host pair timing, actual passive two-row committed decoding and fresh source/owner/lease admission. Original max-sequences six remains unchanged. The eager API pair is1.755× by observed duration, with different completion lengths; component timing does not establish a cycle gain. |
| Large GRPO / CPU 43 native M2; root allocation | Repair the first bootstrap import-order failure before executing the native Marlin M2 lifecycle for the two original first ACTING requests. Source startup minimum passed, but the first4.833s attempt stopped at the preimport guard. Its corrected102.456s successor loaded/compiled but stopped at the single-request internal warmup guard; both failures and exact cleanup/lease releases are retained. A strict two-request warmup successor is being source-proved. Private request-indexed resident hook preserves simultaneous request ownership. | Change original active-sequence limit from one to two only. Original 4.5 GiB KV pool cannot hold two full 32k contexts; the actual first requests have conditional source-level capacity margin, with fresh rendered lengths and allocated cache fit still unknown. Screen unchanged requests at runtime, with bounded failure/cleanup; no reduced output caps or invented seeds. Preserve native tensor cores and per-request density/RNG. |
| Large GRPO / CPU 43 TP2 collective; root allocation | Verify the installed collective on an isolated 5090 pair before admitting two-GPU native inference. Static model partitions divide by two; text storage is approximately9.01GiB per rank before KV and runtime workspaces. | A45s bounded native backend/IPC visibility probe must identify the actual selected backend and validate both ranks, graph and eager paths. Peer-access permission alone does not establish backend compatibility. Actual model fit, latency, numerical accuracy and full-cycle quality remain held. |

Historical compiler/readiness/parent/request failures remain immutable. The initial first-local observer failed before training due to a missing outer plan. Its source-only recovery also fixes the candidate corpus/witness identity join; both corrected control and candidate completed genuine original Adam1 captures; the one-pass localized array diagnosis is closed and same-input FP32 operation references are next. Keep that failure unchanged. Metadata recovery uses retained results; no training runs exist solely
to populate the dashboard. Prepare native M2 before M6 or multi-GPU inference.

The CMU megakernel lecture supplies dependency scheduling and fusion mechanisms,
not measurements of our mixed SM89/SM120 PCIe system. Separate input-ready from
storage-retired events, preserve full reduction fan-in and efficient tensor-core
tiles, and prove scheduler progress before persistent fusion. All 30 P2P pairs
are available, but native peer atomics are not advertised; do not assume a remote
atomic work queue. Communication alone cannot explain the remaining target gap.

Decode prioritizes weight reuse across original concurrent requests, followed by
graph scheduling and measured GEMV/LoRA or attention fusion. A single decode row
can be limited by weight bandwidth even with low useful MFU; require measured
bytes and device intervals before interpreting utilization. Preserve native
prepared W4 tensor-core kernels for the large model. TP2 reduces each rank's
weight work but introduces about120 row reductions per forward; measure that
tradeoff on this PCIe fabric before adopting it. A megakernel still needs correct
input readiness, GPU visibility and storage lifetime; fuse only where the saved
memory traffic or scheduling cost outweighs lost kernel efficiency.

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
