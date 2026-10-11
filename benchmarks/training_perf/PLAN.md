# Active optimization plan

Updated: 11 October 2026, 16:35 IST. All four training recipes are active:
small SFT, large SFT, small GRPO and large GRPO. The original goal is incomplete.
Keep this plan short; immutable receipts retain previous attempts and failures.

## Required outcome

Each recipe must sustain **at least 25% useful MFU for 600 productive seconds**,
with genuine learner updates and preserved training quality. Large SFT comparisons
reserve exclusive GPUs 0–5; other recipes retain their explicitly measured allocation.
Include backward, communication, optimizer, checks and ordinary stalls. Continue
toward hours of consistent training after this milestone. Frozen weights and
productive transfers stay on GPUs through direct P2P; GPU 6 remains excluded.

**All four recipes now target a 32,768-token context window.** This is the
combined prompt, reasoning and generation ceiling, including chat templates,
tool schemas and special tokens, as specified in `data/HARNESS_README.md` and
the existing GRPO evaluation contract v2. Reserve output room from the actual
rendered prompt; compact explicitly before it leaves no generation room.
SFT and GRPO learner segments use the same ceiling. Qualify actual 32K
forward/backward and the 16K-prompt/16K-output serving boundary, then sustained
training and genuine complete cycles. Natural episodes need not generate 32K
tokens. Padding and concatenated independent short documents do not establish
32K attention-span qualification or enlarge useful work. Preserve document
boundaries, positions, loss weights and the original GRPO objective.

The earlier 8K small-SFT and short-context large-SFT measurements remain separate
cohorts. None establishes sustained 25% MFU at 32K. Old full-32K capacity evidence
may be reused only for the implementation and contract it actually represents.
Pending shorter-context training trials are held; sources and receipts stay
unchanged. See `context_contract.json` for the machine-readable target.

Useful MFU uses original useful model FLOPs divided by elapsed time and each
recipe's declared hardware allocation. Large SFT uses the fixed
**1124.1 TFLOP/s dense BF16, FP32-accumulation reference**: three 5090s at 209.5
and three 4090s at 165.2. Replay, packing and communication do not enlarge the
numerator. GPU busy time is not MFU; this reference is not an attainable ceiling.

GRPO needs faster original inference and genuine learner updates, with matched
objectives, requests, samplers and quality. The asserted 70% inference share is
currently unknown. Both recipes have **no qualified complete-cycle result yet**.
Measure learner MFU and whole-cycle MFU separately, including inference, tools,
grading and reloads in the latter. Component improvements do not establish
whole-cycle gains. Do not enlarge the numerator with surrogate or frozen-base
backward work that was not executed, or silently change the reference/allocation.

## Current evidence

The full GRPO work now has three committed packets: native IR QKV/RoPE
operation fusion (`5679b3ef1d5`), actual direct peer/IPC adapter transfer plus
safe reload preparation (`8e87fc0577c`), and retained32K BF16 precision repair
with independent scalar references (`e99011b6f2f`). These are component results,
not a qualified training gain.

New native large-model evidence: all six ranks completed actual32K layers56–59
forward/input-VJP/all14 LoRA gradients, with eight resident raw gathers,
17.26GiB allocated /19.61GiB maximum reserved per rank. The initial all60 run
failed in final-layer59 attention backward: full FP32 gQ needed2GiB while14
additional saved boundaries were resident. A separate exact full32K local/global
comparison now passes all1,207,959,552 gQ/gK/gV elements after storing the
single-writer gQ tiles directly in BF16, saving1GiB global /0.5GiB local.
FP32 K/V fan-in and every matrix/reduction operation remain unchanged.
The full60 retry `grpo31-native-full60-decoder-32k-query-storage-v3` is prepared
and queued with650s rank /680s controller /700s queue bounds,22GiB allocator
and23GiB board-added cap per rank. Full-model fit, head/loss/Adam, numerical,
training-quality and whole-cycle MFU remain unqualified. GPU6 is excluded.

The local three-plane arithmetic repair passes the two originally certified
cancellation coordinates. Of its two remaining gK outliers, an exact scalar
oracle attributes one to the old FP32 reference; the other is a real small
candidate error. Preserve all unchanged thresholds and failures. Global
numerical and actual full-policy quality checks remain dependencies.

| Scope | Measurement | Qualification |
| --- | --- | --- |
| Small / large SFT actual 32K attention | Full **32,768-token local and global forward/backward** operations pass finite, geometry, launch-count, source and cleanup checks on the native head layouts. | Synthetic represented BF16 inputs; operation capacity only. Numerical accuracy, native full-model binding, training quality and sustained MFU remain unqualified. Six natural long examples contain32,078–32,212 tokens each; independent short-document packing is not32K attention evidence. |
| 32K global attention allocator | Same live peaks **2.664 GiB small /6.227 GiB large**; expandable segments reduce reserved memory **7.973→2.742 GiB /11.994→6.297 GiB**. | Same source, geometry, board and allocator cap; diagnostic times may overlap disjoint probes. Distributed CUDA VMM peer visibility, NCCL and full-model lifetime are not qualified. |
| Large-vLLM CUDA C norm/residual/norm fusion | Single CUDA operation passes all six BF16 represented-input cases on each architecture, byte-exact against the C operations in these cases. Captured operation **1.939–1.954× on5090 /1.734–1.740× on4090**; eager Python prototype is slower. | Separate graph pools/static-output/lifetime/source/binary/cleanup checks pass. The actual actor selects native IR norms, which round before learned-weight multiplication; the C comparator rounds after it. Actual compiled fusion remains unknown. Do not activate this candidate against the different actor contract. No actor, training, quality or complete-cycle gain. |
| Small SFT retained 48-update best | **25.1314% estimated useful MFU / 48 updates / 71.6467 s / 30,643.69 input tokens/s**; whole worker 87.1588 s. | Scoped historical endpoint qualification and strict attention-gradient holds remain separate. Not a600s result. The432-update successor below has separate duration/endpoint evidence; it does not inherit48-update quality. |
| Small SFT sustained original six-batch AV route, 8K cohort | **432 Adam updates /651.177 s /24.8861% useful MFU /30,344.574 input tokens/s**; same-loop six-board **1,682,365.13 J**; queue668.735s. Ten complete60s windows decline25.2695→24.6979%. | Duration/count/cache/source-archive/cleanup and all seven endpoint payload scans pass;25% narrowly unmet. All600 Adam step scalars are432, all400 tensors/rank finite, allrank/full adapter hashes agree. Absolute gradients and fresh432-endpoint quality remain held; this is not32K qualification. |
| Small SFT exact gradient transfer batching, 8K screen | **48 updates /71.4945 s /25.1849% useful MFU**; comparable throughput gain **0.213%**. | All294 gradient hashes, losses and norms exactly match the retained48-update control. No sustained32K claim; the gain alone projects only24.939% for the old432-update cohort. Do not rerun that cohort without a sufficient new hypothesis. |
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
| Small-GRPO passive graph2 serial | **810 tokens / 10.293 s**; **808** actual cached one-row graph replays and two eager prefills. | Independent source/request/head/replay/prerequisite/interval/cleanup closure passes. Concurrent attempt failed its CPU-affinity guard and was cleaned up; no comparable concurrent timing. Component timing only; no quality or cycle promotion. |
| Large-GRPO native TP2 communication | Both 5090 ranks pass **16 cases**, each with four changing eager and four graph epochs. Native small reductions use CUSTOM; large reductions use PYNCCL. | Direct GPU readiness/visibility and joined storage retirement verified in the diagnostic. NCCL logs show P2P/CUMEM. Access=1/native atomics=0. No model fit, latency, throughput or quality result. |
| Large-GRPO native TP2 latency | Completed **18.427 s** job: native small graph reductions **12.720–14.416 µs**; 1024×5376 BF16 graph reduction **506.528 µs**. | Independent closure reconstructs all thirty corresponding local GPU-event samples per rank/case after ten warmups, input-ready before timing. Component durations include the measured invocation scope; physical PCIe bandwidth, actor speed and quality remain unknown. |
| Large-GRPO shared-KV native M2 | Original requests completed once: **281 / 230 tokens**, host pair **15.291 s**; whole queued job **135.541 s**. | Independent closure verifies 511 unique committed tokens, 230 two-row steps, native density/finish joins and owned cleanup. One shared native backing is **4,831,313,920 B** under the unchanged **4,831,838,208 B** cap. Diagnostic timing includes observers; no actor or cycle gain. |
| Large-SFT current same-forward attention capture | Child completed native warmup/reset/Adam1 on all six ranks and exported **16 BF16 components / 319,881,216 represented bytes** for original example4/layers0–1. | Parent failure retained; offline metadata recovery passes. GPU5 reproduces all8 captured Y/gQ/gK/gV components exactly; GPU4 shows small cross-architecture differences. Current and native FP32-reference relative L2 errors are about0.15–0.17%, with sparse coordinate outliers and zero row failures. FP32 oracle itself shifts across architectures; numerical/pilot/broader qualification remains held. |
| Large-SFT reverse raw-weight prefetch | Actual queued warm/reset/Adam1 succeeds on all six ranks; raw237 / async236 / synchronous1 gathers, with finite220-parameter Adam state per rank. | Exact route/ordering closure passes. One-update diagnostic only, no comparable speedup or sustained/quality promotion. Current-route profile V4 child completed; stale parent verifier recovered offline. V2/V3 and parent failures remain retained and are not performance points. |
| Large-SFT current complete profile | Rank5 trace **393,144,952 B / 191,003 kernels**. Attention120forward+60VJP has0.654s linked GPU union versus2.487s CPU scope duration; backward raw gathers0.551s. | Child completes original Adam1; parent rejects its stale256MiB verifier. Offline native/actual-observer metadata closure and one streaming trace read pass. Profile overhead included; gaps are observed opportunities, not proven removable time. Exact-arithmetic attention graph operation now passes on both SM120 and SM89; distributed integration is being prepared. |
| Large-SFT exact-core graph operation | **GPU5 forward2.158× /VJP2.429×**, GPU4 forward1.607× /VJP1.921×; original represented BF16 inputs, copy/replay/owned clones included. GPU5 preparation0.699s. | Both architectures graph/native full outputs exact and finite; two keys, ledger/output lifetime and allocator caps pass. Operation gains do not establish full-training MFU or quality. Coordinated all-rank capture and actual multishape fit remain pending. |
| Large-GRPO native resident input VJP | Synthetic native W4/BF16 operation passesM1/2/6/64: forward/dX relative L2≤0.1691%; reference spread≤1.612e-7, zero outliers, FP64calls0. Whole queue13.160s, extra GPU226,394,624B. | Actual controller/permit/source/library/UUID/cgroup/cleanup closure passes. Original checkpoint inverse, full-policy gradients, genuine optimizer updates and complete cycle remain pending. |
| Large-GRPO original checkpoint resident input VJP | Actual layer0 Q packed-W4/scales inverse is exact; original8192×5376 projection passesM1/2/6/64 forward/dX numerical gates, zero outliers and FP64 calls. Selected original payload49,545,232B; extra GPU574,391,296B; queue16.083s. | Original-weight operation only. Full32K policy gradients, genuine optimizer updates, quality and complete cycle remain unqualified. |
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

Current priority is the user's full GRPO request, while preserving the unfinished
large SFT utilization goal. The previous goal turn produced actual kernel and
transfer evidence. The current boot and queue owners were rechecked; historical
closures remain attached to their original boot, not relabeled as current runs.

| Priority / owner | Next bounded decision | Verification |
| --- | --- | --- |
| Root / CPU43 then GPU5 | Resolve the one certified residual local precision error, then test global repair on the retained fixture. | Three-plane same-fixture result is retained. Two old certified errors repaired; one remaining candidate error is real and one old FP32 outlier is reference error. Keep original budgets; no full numerical promotion. |
| Default Sol agent / CPU45; root allocation | Measure the full60 decoder32K VJP after byte-exact query-storage repair; all sources pinned. | Four-layer operation passes all6 ranks. Full60 backward hit the2GiB global gQ buffer. Direct BF16 final stores are byte-exact at32K; full retry bounds650/680/700s with22GiB allocator. New controller parent-death cleanup passed an actual CPU kill test. Fit and quality remain separate. |
| Root / next native-policy decision | Complete native actor/learner norm, attention, RoPE, head and LoRA gradient alignment; then genuine original K6 update. | No actor-valued surrogate gradients. Preserve original objective, action masks, rewards, Adam, RNG and consumed-group history. Full60-layer fit and balanced16K+16K serving remain dependencies. |
| Root / reload integration | Bind direct P2P staging and actor-local CUDA IPC into complete adapter reload. | Actual four-tensor changing-payload transfer passedGPU2→GPU0→separate actor process. Full100/220 tensors, actual vLLM slot, exact actor environment, request/graph quiescence and TP2 remain unqualified. Single-slot failure is fail-closed; preserve donor storage until retirement ACK. |
| Root / sustained measurements | After genuine updates and full-cycle prerequisites, measure the original whole cycle and learner separately for600 productive seconds. | Include tools/grading/reload/stalls and all allocated GPUs. Throughput, measured board energy, DRAM and PCIe bandwidth have explicit scopes.25% useful MFU is still unearned; component timing and extra arithmetic never enlarge useful work. |

Large and small SFT reuse the32K attention and grouped resident-lifetime work
where their contracts match. No short-context repetition or training for charts
is queued. The original nativeM2 profile failed before an original request,
with a readiness deadline; retain that failure. Its process is terminal.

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

Use normal inherited sub-agent defaults; project model and thread-count overrides
have been removed at the user's request. The current session advertises four total
active slots, including root. Use available slots for independent critical-path
work and keep GPU comparisons isolated. Do not resume the stopped Astra agents.

The current single-GPU large actor holds lab EX throughout its job, blocking
otherwise disjoint cards. A source-only phase proposal retains EX through sealed
launch, SH plus GPU0 EX during work, then exact stop/terminal before bounded EX
reconciliation. Its scheduling and failure proof remain required before adoption.

Dashboard engineering is parked. The existing quiet local receipt refresh stays
enabled; no model runs or dashboard redesign consume this optimization cycle.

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
