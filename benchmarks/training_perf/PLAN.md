# Active optimization plan

Updated: 13 October 2026, 00:11 IST. Training work is authorized and incomplete.

## Immediate allocation and critical path

Three default agents and root are pursuing independent tasks. Four bounded
operation screens are queued: grouped D512 decode on physical GPUs2 and5,
and a single prealigned BF16 mask constructor on GPUs1 and3. Each reserves one
card, two CPU threads, 8GiB host RAM, 2GiB Torch allocation, a120s consumer and
180s queue bound. The previous decode runs on both architectures failed while
loading the Triton helper DSO before kernel compilation; those failures remain
retained. New parents request executable private tmpfs. Actual outcomes are
unknown until terminal receipts; concurrent timings remain provisional.

A150s native large first-prefill diagnostic is source-prepared separately.
Its170s parent target is soft; the queue180s and consumer150s/KILL+5 bounds are
independent. GPU caps31300MiB/22500MiB require fresh headroom checks; no new
full-model dispatch is admitted yet. The primitive mask and its router
integration are distinct qualification stages. A shape/allocation witness and
parallelism roofline plan are being prepared. Any single-active-card BF16 bound
is conditional, not evidence that our hardware limit has been reached.


Default agents completed the cache witness, selected-query prototype/binder,
attention numerics, peer-route and zero-signal audits. The next independent
tasks are a grouped-KV decode kernel screen and large-prefill memory diagnosis. Root owns admission and
leases. The new small12 and large14 warmed probes both closed with two callbacks
and a genuine positive-LR update, using private caches and a read-only runtime.
These short matrix episodes establish functional learning, not 32K occupancy,
convergence, sustained MFU, or a speed improvement.
Reserve GPUs0–5 together for isolated600s measurements. Concurrent diagnostics
do not qualify isolated speed, bandwidth, energy or sustained MFU.

Controlled LongBench jobs from another thread use all-GPU reservations. The
Llama900 and small pilots are closed. Small LongBench pilot8 completed a real
31K learner update after seven naturally zero-signal groups. Its bounds-only
change preserves rewards and G2. The controlled small sustained900-v8 baseline
is closed; its measured window had no fresh learning signal. Consult current
owners/leases before admitting another GPU job. Do not dispatch competing work, change its sources,
or treat reserved idle cards as free. GPU6 remains excluded.
Consult local queue status at admission/completion; monitoring stays quiet.
Both source-reviewed attention diagnostics completed on disjoint physical
GPU5/SM120 andGPU2/SM89. All offset/padding and grouped-KV numerical cases passed
within declared tolerances; full-model quality remains unqualified. Each has a120s worker,
180s queue bound,2GiB allocated VRAM cap and32MiB output cap. Existing long-prefix
controls are reused. Queue/parent enforce fresh actual leases and reject existing
compute owners; these diagnostics cannot qualify isolated timing or MFU.

Corrected small10/large13 profiles restored native wrappers and computational
guards but exceeded the unchanged16MiB trace acceptance limit. Full traces and
failures remain retained; analyze them without rerunning for smaller files.
Small10's captured interval is mostly cold compilation. Its actual placement
puts all35 text decoder layers on physicalGPU3; physicalGPU4 mostly holds the
large per-layer embedding table and auxiliary modules. Parameter-byte balance
does not establish compute balance. A serial layer split alone cannot promise
overlap or faster generation. Large13 likewise does not prove a hardware limit.

The new warmed traces also exceeded their unchanged16MiB acceptance limit, but
their native learner runs completed. Full small32.65MB/large64.87MB traces parsed
without truncation; stop and wrapper restoration passed. Small records all280
attention kernels on physicalGPU3. Large records3280 TinyGEMM launches and no
captured cross-device kernel overlap; a blanketM2 dequantization fallback claim
is contradicted by these kernel names. CUDA-only capture leaves host/compile
attribution unknown. Kernel gaps are not themselves a measured MFU or idle rate.

The old103 keeper expired naturally at15:07:37UTC. Fresh empty keeper2 is bounded
from15:09:39 to21:09:39UTC onCPU40. Its installer was rejected before downloading
because a controlled benchmark had started. A retained exact103 environment
copy on/alex passed the current103 metadata/21source/stat bridge in1.97s and
served both new workers read-only, with separately monitored private caches.
Original installation IDs are historical provenance. Full current payload
immutability remains unknown; recheck listed stats/sources before new imports.
The goal tool still reports the old maintenance pause. No goal/objective or
accounting replacement is authorized; automatic continuation needs app resume.

The official Unsloth reference completed100 scheduled updates across the retained
33-step prefix and restored67-step continuation. Adapter/optimizer/scheduler/RNG
restoration passed, and genuine changes were audited at34 and100. RNG advanced
during interrupted generation34; the continued trajectory differs from an
uninterrupted run. Held-out results were unchanged. Its default4K/r32/G2 workload
is a separate baseline, not a32K result or convergence gain.

Multi-GPU parameter placement passed actual small two-GPU and large three-GPU audits.
Large11 also passed all410 native packed modules and returned native-stop106
rollouts with nonzero reward variance. Small7 and large11 passed scoped model/head
monitoring, then stopped before an update because the strict functional-input
guard rejected CPU integer padding metadata. Actual native loss source proves
this field is unused at that seam. Small8 removes only that field from a shallow
copy there; all used tensors, caller data, context and native math are preserved.

The small LongBench900 baseline closed with a930.99s completed-cycle hull.
Its11 measured cycles all had zero reward signal; the only audited update was
before the window. All-six PM byte coverage was retained, but useful MFU remains
unknown and raw matrix estimates credit zero-signal learner work. Do not promote
that source estimate. This is a learning/measurement qualification failure.

The first all-six large pilot stopped after model loading: its native planner
usedGPU0–4 and leftGPU5 without weights, while an observer incorrectly required
weights on every visible card. No generation/learner failure was reached. An
observer-only correction validates actual map/parameter consistency and CUDA
residency, records unused cards, and preserves native placement and math.
Existing sources/failure stay retained; the next bounded pilot uses fresh
keeper2 identity and unique receipts. Genuinefit/update is still unmeasured.
Current-boot peer-access queries areTrue for all30 directed GPU pairs. Recent
remote-memory correctness/bulk timings coverfourpairs; other actual wire paths
and current throughput remain unknown. This stop was not a P2P rejection.

The corrected placement pilot passed its observer, then the queue killed its
parent when GPU0 added memory reached30,070MiB above the30,000MiB cap. The owned
container is terminal137/OOMKilledFalse and retained; no nativeCUDAOOM or model
fit was established. Do not read this guard cutoff as a physical ceiling.

Two default-off grouped8head D512 decode screens are now prepared onGPU5/GPU2,
behind the current foreign smallG8 andGPTOSS20B reservations. They avoid explicit
KV repetition and use stableFP32 split merging, with an inference-only contract.
120s/2GiB/32MiB bounds and reference tolerances are declared. Compile, numerical
accuracy, cache-layout compatibility and speed remain unknown. All candidate
sources are pinned; dispatch uses actual owned leases. Larger groups and other
models are separate cohorts, not speedups over the retained G2/Gemma baselines.

Next decisions, in order:
1. The four composed-loss numerical cases and CPU/D2H guards passed operation3;
   operation2 separately reproduced the cold unsupported-hook failure. Both raw
   overall failures and the cached negative's UNKNOWN remain retained. Reuse
   this joined operation evidence for the source-proven dead metadata route;
   do not relabel the new helper as the old GPU-tested helper.
2. Reuse the passed functional pilots. Prepare warmed CUDA-only profiling and
   source-backed generation scheduling hypotheses in parallel. The real31K
   LongBench learner requested30.65GiB inside native SDPA before any optimizer
   update; generation fit alone does not establish training fit. A retained
   SM120/D512 efficient-attention forward/backward probe passed with repeated
   K/V and math disabled. The foreign repair pilots already implement that
   workaround: small pilot8 now passed with finite gradients and an audited
   parameter change at step8. It has no measurement window and qualifies only
   functional learning. Large Q32/KV4/D512 causal/boolean128 numerics and causal
   31K finite FW/BW already passed separate SM120/SM89 probes. Reuse these controls
   rather than dispatch duplicates. New numerical checks target only uncovered
   absolute offsets, padding masks and grouped-KV gradients.
   Audit actual cache extents and query dependencies before proposing removal
   of masked work. All old failures, sources and controls remain retained.
3. Reuse the live sustained900-v8 measurement; do not duplicate it. Measure
   complete600s baselines, actual
   context occupancy, each minute's useful MFU, byte counters and board energy.
   Profile generation, CPU rewards, learner work and GPU imbalance separately.
   Model placement alone does not establish parallel GPU execution; scheduling
   changes need matched objective, update and quality comparisons.

Source audits also show that small layers15–34 share K/V from full-prefix
producers13/14; a private selected-query learner/prefill path is possible only
with offset-correct masks and producer-gradient verification. Large has60layers
and zero shared-KV layers, so that hypothesis does not apply to it. Static-cache
source returns backing capacity; actual runtime lengths remain unrecorded. The
next lightweight shape witness distinguishes capacity from valid positions.

The source-bound FLOP contract now rejects missing pass/cache/mask/device/call
witnesses. Selected-logprob functional VJP and its saved-gradient backward do
not earn head GEMMs. Actual runtime numerator remains unknown. The current-boot
GPU2/AD102 andGPU0/GB202 passive PM20 probes passed on the current boot. All-six
under-load coverage and common energy/query brackets remain separate gates
before a qualified MFU measurement. The closed small900 interval retained all-six
PM byte coverage but did not qualify useful MFU or learning.

The completed default reference spends90.37% of measured training wall in
generation,8.43% in remaining rollout preparation/rewards and1.03% in learner
calls outside rollout. These retained phase brackets justify generation profiling
next; they do not establish the32K adaptations' bottleneck or a hardware ceiling.

Fresh official NVIDIA peer diagnostics passed remote-memory correctness on all
four shard-group edges:0–1,0–5,1–5 and3–4. Synthetic payload rates were26.26–28.09
decimal GB/s; these are diagnostic copy timings, not training bandwidth or a
physical ceiling. Actual training transfer routes still need profiling.

Only new outputs use the existing /alex NVMe with2.5TiB free. The root filesystem
has under8GiB free. Retain all old inputs, sources, checkpoints, failures and
controls. Do not extend or restart an expired keeper.

## Current priority and success criteria

The updated goal covers six recipes: small/large SFT, small/large vLLM inference,
and small/large GRPO, under the **32,768 combined-token cap**. Establish a
reproducible baseline, profile the dominant bottleneck, rank concrete changes,
implement and qualify them, then repeat. Sustained validation needs a continuous
600-second interval after warm-up, including communication and waits, useful MFU,
actual DRAM/PCIe counters, board energy, per-GPU and aggregate time graphs.
Natural documents/episodes need not pad to32K; padding and independent short
segments do not enlarge useful work. Preserve masks, original rewards, actual
behavior q, clipped GRPO objective, zero-variance skips and genuine Adam updates.
GRPO measurements include complete actor–learner cycles, with phase times separate.

Progress through10%,15%,20%,25% useful MFU. A milestone requires every recipe to
meet the target over the full600 seconds **and each of ten one-minute windows**,
with appropriate numerical and behavior/quality evidence. Existing SFT averages
alone do not prove the new per-minute requirement. Inference includes prefill
and decode; GRPO includes rollout generation, rewards and learner updates.
Extend validated gains to hours. A flat graph does not prove a hardware limit.
Earlier8K small-SFT and<=2K large-SFT cohorts remain separate retained evidence.
Do not compound their gains or substitute inference operation timings for GRPO.

## Unsloth GRPO baseline first: latest user priority

Establish speed and learning evidence before further GRPO optimizations. First
extend the pinned official E2B matrix GRPO reference beyond its two-step functional
slice. Keep its default4096/rank32/G2/BNPO/100-step schedule as a separate cohort.
Record actual completed updates and generated/learner token counts, complete cycle
and phase times, reward components/variance, learning curves, held-out checks,
board energy and available utilization counters. The earlier configured100-step
trainer rates from an actual2-step run are not a baseline or convergence proof.

Then adapt the reference to E2B and Gemma4-31B with LoRA rank32 and the32768 combined
cap. Verify model/precision/template/reward/seed contracts and true distributed
placement before measuring600s and one-minute windows. Raise context caps without
padding useful work. Treat official default, requested32K adaptations and native
SWE/QAT cohorts separately. Use the same inputs and quality criteria for later
optimization comparisons. Record learning that does or does not occur; a completed
schedule alone cannot establish convergence.

Three default agents own disjoint CPU work: official notebook/reward/learning
contracts, isolated environment/model compatibility, and actual multiGPU/DDP/FSDP
support. Root alone authorizes setup and GPU jobs after fresh leases/owner checks.
The expired keeper2 is retained and will not be restarted; its tmpfs environment
requires a freshly bounded isolated rebuild. All original sources/results remain.

The exact101-package environment4 was installed in keeper3, bounded to six
hours from06:29:42UTC; expired keeper2 remains untouched. Stock100 referencev3
closed before model loading: its cap-dropped root consumer could not write the
host UID/GID1000 output directory. The first caught exception was obscured by the
failed final receipt write; preserve that uncertainty and the terminal permission
failure. Explicit0770 permissions on both new output/work folders and supplemental
hostGID membership passed an actual CPU-only write check under umask0077.

Source-identical worker3 ran through corrected controllerv4. The local queue
launched it at07:29:22.975476UTC (12:59:22IST), reserving GPUs0–5 for an isolated
comparison while GPU2 performed the stock single-GPU reference. A host reboot
interrupted the run after60 completed callbacks, last persisted at08:45:04UTC.
At least one genuine parameter update is verified; intermediate parameter deltas
were deliberately not all audited. The original worker receipt remains unclosed.
No final trained adapter was saved, so this is partial learning evidence and
cannot be resumed at step60 or promoted to a completed/converged baseline.

Both owned containers are terminal after the new boot; their objects, pinned
sources, logs, inputs, initial control and partial receipts remain retained.
Root reconstructed only a clearly labelled external-reboot recovery receipt
after checking the exited containers, missing old PIDs and all seven available
lease locks. Exact interruption time, original process exit status and reboot
cause remain unknown. The local queue now has no orphan, running or pending job.
GPU6 stays excluded; monitoring notifications remain disabled.

Critical path: rebuild a freshly bounded CPU-only environment, preserve and
analyze the completed60-step intervals, then establish the unfinished Unsloth
baseline with durable intermediate adapter/optimizer controls. The new full103
hash lock adds TF5.8/CT0.17/loguru0.7.3 for native packed31B-QAT support; all selected
dependency metadata passes, but no new runtime or GPU qualification is implied.
This is a separate library cohort from the interrupted TF5.5 stock reference.
Prepare rank32/32768 E2B and31B sharded runners concurrently; use actual installed
source gates and CUDA placement/update outcomes before sustained measurements.
No GRPO optimization is admitted ahead of honest speed and learning baselines.

The fresh103 environment is installed: corrected direct-wheel install2 passed
in274.811s, all103 exact versions and dependency checks pass. The first attempt's
xformers hash mismatch remains retained; the corrected transport accepts only
previously verified artifact hashes. Actual TF5.8/TRL sources required the earned
boolean-availability adapter; its exact target bytes passed a CPU-only application.
Twenty-one actual installed source hashes are bound in the runtime gate. Imports,
CUDA loading and quality are separate outcomes. Reordered identical Docker mounts
now pass canonical comparison; altered mounts still fail.

Reference5 launched at09:41:25UTC (15:11:25IST), controller PID34907. It reserved
GPUs0–5 exclusively while GPU2 ran the stock4096/rank32/G2 original100-step
schedule in the explicitly separate103/TF5.8 cohort. It closed after33 callbacks
and at least one directly audited positive-LR parameter update. It retains
standard LoRA/optimizer/RNG saves at20/40/60/80 plus final or controlled partial,
with file/directory fsync and2GiB aggregate guards. Checkpoint time is outside
individual step walls and included in whole training wall. No step60 continuation,
qualified speedup, convergence or32K/MFU result is claimed.

The step20 trained checkpoint is actually saved and fsynced: adapter238,986,960B,
optimizer/RNG99,699,153B plus small metadata; all recorded sizes match disk. Writer
and fsync cost0.690455s, including0.070700s of fsync. These are actual new-cohort
sizes, not the old101 prediction; a snapshot does not certify all intermediate
updates or exact mid-step continuation. Subsequent boundary/final saves stay
bounded and retained. The interrupted60-step control remains untouched.

The large31B native-QAT/rank32/32768 two-update packet and its independent source
review are CPU-prepared; actual packed loading, gradients and CUDA placement remain
held. Fresh native metadata2 verifies the unchanged header/sidecars after reboot;
full tensor hashes are still unknown. E2B32K packet2 is being rebound to actual
TF5.8 source: shared KV now has an explicit argument/dictionary API. Preserve the
earlier101 packet rather than reusing its passive observer against the new API.
E2B packet2 and both new103 root parents are prepared/default-off, with actual
installed-source and fresh-boot guards; GPU admission waits for baseline readout.
The conditional31B cache constructor issue is CPU-proved: zero shared layers can
select full caches for all60 layers rather than50 sliding/10 full caches. The
59.056GB versus7.046GB B2/32K figures are logical predictions; actual runtime class,
resident allocation and transferred bytes remain unknown. No running code changed.

The already-started vLLM head-gap diagnostic completed normally; no further GRPO
optimization job is admitted before baseline work. Small-SFT metadata capturev3
is ready/source-reviewed but held for this user priority. Its v2 attempt failed
before training because manifest.environment omitted the required allocator flag.
No forward/backward/archive was produced; preserve the failure and strict guard.

## Current bounded work after maintenance

The same goal resumed with its original accounting. Native small GRPO TRAIN#49
`fastapi_11355` cycle13 completed in899.678s, with six zero rewards, zero variance
and no backward/Adam update. Actual-q maximum error0.81368 exceeds0.1; mean0.01617
is below0.02. This is a completed lifecycle, not qualified learning. Selected
GPU0/2 energy is181,536.81J over896.152s; all-six whole-job energy remains unknown.
Do not dispatch another rewardless cycle without a new causal hypothesis.

The FA4 backward failure is traced to a stride8 R2P assumption applied to actual
stride16 MMA columns. A private explicit-coordinate mask removed all seven leaked
future KV rows and reduced dQ/dK/dV relative error from42%/49%/4.8% to0.245%/0.228%/
0.207% on the same retained32K input. Original coordinate gates still fail both
native and candidate. A31,788-byte CPU audit finds cancellation ratios72–131 at
shared Y outliers; modeled BF16 probability-rounding errors can exceed those
coordinate scales. Actual failing values remain unknown. Preserve the old gates,
inspect true normalized outliers and the whole-pilot first divergence before
promoting training. Padding alone is rejected; do not repeat that diagnostic.

The original large vLLM M2 profile now completes with current-boot identity guards
and verified cleanup. Its418 naturally generated tokens take12.215s (34.221tok/s),
separate from the older511-token/15.291s result; no comparable speedup is claimed.
Sampled decode forward median13.04ms contrasts with adjacent stream gaps35.37ms.
Those gaps may contain GPU head/sampler work, copies, host work and waits; they are
not proof of GPU idleness. With remaining gaps fixed, deleting forward work gives
only a conditional1.365× sample speed ceiling. Prepare passive head/sampler/hash
attribution first, preserving actual-q, prompts, seeds and precision. Both boot
binding failures and their exact source controls remain retained. The closedv3
profile now measures32 M2 batches: forward median12.917ms, head1.673ms and sampler
0.318ms, with35.402ms adjacent gaps. Three durable receipt categories cost about
31ms per batch in their measured disjoint wall union; this is JSON/open/write/
flush/fsync time, not fsync-only or a complete partition of the CUDA gap. Four raw
D2H calls total about0.31ms per batch; copy batching is not the first measured
bottleneck. Actual492-token outputs and all1476 q/current/raw receipt joins pass;
no comparable speedup, sustained MFU or GRPO learning is claimed. Keep candidate
work prepared while the user-requested Unsloth baseline takes priority.

Mirage revision`f9eb70c254acefc9f3667b2a973d0dcf25471fce` is pinned. Private SM120
routing/shared-memory fixes and a native-IR RMSNorm primitive are CPU-prepared.
The eager-operation control does not establish actual actor Inductor fusion cost;
hold its GPU screen while attributing the larger measured gap. Full-model Gemma4
attention/sampling and PCIe remote-signalling contracts remain unresolved. No
Mirage GPU speedup or absolute hardware limit is measured.

Independent CPU tasks: prepare the next bounded vLLM gap profile, inspect the
small-SFT full-path gradient divergence, and design Mirage candidates from actual
head/sampling contracts. Root alone refreshes admission and dispatches GPU work.
GPU monitoring stays local and quiet. Sources are frozen for every running job.

## Baseline evidence and next decisions

| Recipe | Sustained32K-cap baseline | Next dependency |
| --- | --- | --- |
| Small SFT | Original **17 genuine updates /607.237s /6.451% useful MFU**. The corrected original-loop observer completed17 updates; actual shared600s useful MFU **6.309–6.529%**, all-six whole/minute counter coverage passed. Latest distinct-boundary606.854s loop:5401.8 input tokens/s,1,443,896.552J six boards. | No comparable gain claimed. The32K pilot completed real updates at≈15s but failed raw-gradient/state gates. Its retained32K local attention operation matches original outputs and complete VJPs; locate the full training path's first divergence before another pilot. Numerical and pilot/broader quality remain held; no sustained MFU promotion. |
| Large SFT | Original **3 genuine updates /676.362s /11.704% useful MFU /855.3 input tokens/s /2530.47W six boards**. The new original-loop run gives **12.131–12.249% useful MFU bounds over an actual shared600s**, all-six counter/ten-window coverage passed. | No comparable gain claimed: different window endpoints. Per-minute MFU varies substantially; some minute upper bounds are below10%. Numerical, pilot/broader quality and all-six observer overhead remain held. Exact power for the same minutes is unknown. Backward≈181s/update, forward≈44s; gradient sync≈15ms. |
| Small vLLM inference | No independently qualified continuous600-second prefill+decode baseline with ten one-minute MFU windows yet. Existing inference components and actual rollout receipts remain retained. | Bind useful query/head/attention FLOPs to actual scheduler rows and an explicit allocation; preserve32K combined cap, precision, sampling and concurrency. |
| Large vLLM inference | No independently qualified continuous600-second prefill+decode baseline with ten one-minute MFU windows yet. Current single-row actor and header-derived roofline remain separate component evidence. | Quantify prefill/decode, actual cache reuse, concurrency, launch/wait time and per-GPU imbalance before selecting persistent/fused scheduling changes. |
| Small GRPO | **No qualified complete-cycle result yet.** Actual32140-token selected-score/unit VJP fits GPU2:100 finite gradients; allocator18.45GiB live/19.73GiB reserved. No reward or Adam was fabricated. | Connect resident FP32 tiled learner to original K6/task order and actor reload. Synthetic operation references pass; retained1530-token full-policy comparison fails declared gates. Ablation isolates MLP score drift; attention-only scores are exact but gradients differ≤3.203%. Absolute accuracy remains unknown. |
| Large GRPO | **No qualified complete-cycle result yet.** Original BF16-softcap selected-head unit VJP fits all six cards with220 finite gradients and unchanged agreeing adapters;0 Adam/0 cycles. | Passive native layer0 K/V observation reproduces the earned rollout. Compare the original full learner row before resuming score-qualified cycles; inference component results remain separate. |

Both SFT baselines use the same six natural documents,32078–32212 tokens,
with original supervised loss and direct GPU gradient reduction on GPUs0–5.
The small recipe needs frozen native MLP chunks to fit; the large recipe uses
native W4/BF16 forward, represented BF16 input VJP and FP32 tiled attention with
native storage retirement. Every arithmetic qualification hold stays visible.
Board energy sums each rank's slightly different measured endpoints; excludes
CPU/RAM/PSU. Counter bytes have near-complete coverage but unknown edge bytes,
so displayed whole-loop bandwidth is an explicit lower bound, not an exact average.
Device counters include observed graphics owners; PCIe endpoint traffic does not
identify cable payload or distinguish host from peer traffic by itself.

Useful MFU excludes checkpoint replay, packing, padding and communication. The
six-card dense BF16/FP32-accumulation nominal reference is1124.1TF/s; DRAM nominal
reference8400GB/s. PCIeGen4x16 encoding capacity31.507692GB/s/card/direction is an
endpoint reference, not a proven fabric ceiling. GPU busy percentage is separate.

## Current decisions and critical path

The separate **Unsloth GRPO reference now completes a genuine learner update**.
Compare its generation, rewards and update contract with the native implementation;
the official notebook and dataset remain a separate cohort. Native SWE TRAIN#49
reset/reference/empty controls passed in15.509s; the actual cycle then completed
without a learner update. Inspect score and reward evidence before another cycle. FA4 compiled onSM120 but failed
backward accuracy; diagnose before integration or timing. Independent source
work continues on CPU. Root alone dispatches after checking owners and leases.

1. **Large SFT arithmetic and performance.** The fused global dK/dV contraction
   passes the retained nonzero32K operation screen and takes5.189ms versus
   20.649ms native (3.9794×, three paired repeats). The masked full tile is an
   exact-zero regression. Smaller launch tiles were about3×/1.5× slower;
   retain the original64×64/eight-warp candidate, default off.
   The complete historical1924-token FW/VJP screen failed unchanged native and
   fused Y/gQ coordinate limits (15/88 outliers); all exact-zero rows pass.
   Steady whole-VJP timing was stopped. Check the shared outliers with sparse
   CPU higher-precision diagnostics on identical retained inputs before changing
   arithmetic. The sparse CPU audit confirms real native errors and saved
   FP32 reference drift at a few coordinates. The native intermediate capture
   then reproduced the outliers: logit accumulation, BF16 residual packing and
   contraction rounding contribute. The candidate-only VJP then passed direct
   gradient-difference diagnostic bounds against earned native: K/V relativeL2
   4.10e−6/4.53e−6, zero significant outliers, eight sampled Q rows exact.
   The real32K warm-up/reset/one-Adam fusion pilot completed on all six ranks.
   Rank0 measured226.149→215.563s/update (1.0491× provisional throughput);
   declared state/moment checks failed. Retained first-moment analysis found
   79,519 changed signs,99.9937% involving native moments≤1% of tensor peak.
   This diagnoses first-step sensitivity, not absolute gradient or training
   quality. Preserve the failed gates; no sustained MFU promotion or native
   rerun. Six exactly identical closed candidate state replicas now share one
   inode, with hashes and all original paths retained; native control untouched.
2. **Ten-minute measurement.** The actual one-update observer capacity run
   completed native work but cannot prove minute-by-minute useful FLOPs. All
   six strict CUPTI timestamp checks failed. The short loaded event-query
   overhead screen passed onGPU2:24 distinct markers, maximum width1.189ms,
   median overhead<1%. Use actual NOT_READY-before / firstSUCCESS-after bounds,
   with missing/error/straddling work unknown. No tolerance relaxation or
   interpolated completion times. The original full600 loop completed in921.065s,
   with three actual Adam updates and complete bounded capture on all six cards.
   All-six PM integrity and ten-minute window coverage passed. Minute MFU bounds
   show high forward-work periods and much lower backward periods; no25% sustained
   target or hardware limit is established. Original676.318s board-energy scope
   remains separate from common600/minute energy, which lacks query brackets.
   The small observer's corrected launch completed the unchanged native600 loop:
   all6 native17 updates,204 FW/VJP records, no observer/counter failures,
   all60 per-GPU minute counter windows covered. Retain the setup failure and
   both source versions. Small attention consumes≈28.4s of the35.4s profiled
   kernel union. Native CUTLASS supports local-window tile pruning, but HF SDPA
   does not pass its window hint. The prepared operation explicitly supplies512
   to both native FW/VJP; generated low-level autograd omits the backward hint.
   The retained8166 screen completed in5.118s. Native/window relativeL2
   errors against FP32 are alike; direct Y/dQ/dK/dV deltas pass with no
   coordinate outliers. Original timing was correctly held. A separate three-pair timing
   diagnostic then measured247.198→19.729ms (12.529×) without recomputing the
   oracle or changing absolute accuracy gates. Retained profile joins locate
   21.670s local attention and6.748s global attention in35.381s device union.
   Prioritize a32K local-window pilot plus global-backward staging/reduction
   tuning. The current native global operation already uses25 key splits and
   200 CTAs; fewer splits trade staging traffic against parallelism. The
   historical8K gain does not qualify32K MFU. Retained large32K four-layer
   event bounds also distinguish slower groups containing global attention,
   but do not isolate attention time or establish a removable-time floor.
   The actual32K local-window pilot completed all6 original warmup/reset/Adam1
   lifecycles in47.783s; measured updates were15.007–15.013s. Its raw-gradient,
   moment and parameter gates failed: rank0 raw-gradient relativeL2 reaches
   0.719. Preserve this rejected candidate and its real409MiB layer33 operands.
   Diagnose native-mask/window/default-split/one-split VJPs on those same32K
   inputs before any600s run; the older8166 strict-deterministic screen is a
   separate operation cohort. Profiled control timing cannot qualify a gain.
   The first32K operation attempt failed before math on a metadata key mismatch.
   Its sole-key repair completed in8.143s: original masked SDPA, default window
   and one-split window all closely agree on full outputs and VJPs, twice each.
   This rejects the simple default-split explanation at captured layer33;
   whole-pilot raw-gradient failure remains. Inspect the original/candidate
   full-path binding and first divergence; no new oracle, training or MFU claim.
   CPU joins exclude different seeds/reset sources and pre-/post-reduction
   gradient boundaries. Prepare one repetition1 ablation disabling nonreentrant
   checkpoint early-stop, with passive replay/shared-KV metadata and original
   raw-gradient checks before clip/Adam. The custom window Function saves a
   different tensor set, which may change replay over mutable shared-KV state;
   this is a hypothesis, not an established cause. Preserve full32K and all6
   original warmup/reset paths; cap diagnostic100/110/120s and export raw grads.
   The actual early-stop ablation reached all six raw-gradient exports, then
   failed on an exclusive report-file collision. CPU recovery reused those
   gradients without training: all six agree exactly, but native relativeL2
   still reaches0.713 against0.02. Provenance confirms the intended full replay.
   Missing measured loss/norm/time stay unknown; no numerical or speed promotion.
3. **Large GRPO correspondence.** The auxiliary-output diagnostic changed the
   original score by0.025623 and was rejected for layer attribution. The passive
   existing-cache check then completed in36.243s: exact original q/full sampler/
   finalhidden/cache reproduction, actual1216 computed+394 scheduled tokens,
   one16KiB layer0 K/V row at actualslot3161. Next: compare post-normalization/
   RoPE K/V with the original full1646-token learner row. Its first observer
   attempt stopped in22.387s at a hardcoded older backend-name guard, before any
   q/KV forward. The repaired resident binding then reproduced all six original
   q vectors and final-hidden hashes exactly; the original q gate still rejects.
   One captured learner K/V row differs before attention, mostly1–3 BF16 steps.
   The retained-row norm check found current C equals stock HF exactly and native
   IR differs only by one BF16 step. All421-norm ablation was already paid and
   still leaves the full score gap, so do not repeat that q-only experiment.
   The passive native attention seam completed and exactly reproduced original
   q/sampler/hidden/cache controls. Learner1 admission failed before GPU dispatch
   because a review writer returned None. Append-only learner2 completed
   in32.776s; all six learner q/hidden controls reproduce and the original q
   guard still rejects. Paired layer0 relativeL2 drift is0.411% Q,0.285% KV,
   0.350% output. Retained own-input CPU references give0.141%/0.138% output
   relativeL2 error for native/learner. Q/KV substitutions support input drift
   at this layer but do not explain the full score gap. One retained action's
   1.745 log-probability gap changes its importance ratio to0.175, materially
   changing its training weight. Prepare a passive60-layer depth sweep while
   preserving the original q/sampler/hidden controls and quality guards.
   Native depth1 preserved original q/sampler/hidden/cache and all50 local
   rows, but its composite guard rejected all10 global rows. Retained manager
   logs and the installed page unifier establish local16/global32 cache tokens
   per equal-byte page; global reads need51 pages for1610 keys. Append-only
   depth2 keeps original math/controls and records actual guard predicates.
   Corrected native2 captured all60 layers and exactly reproduced original
   q/sampler/finalhidden/cache controls. The paired full1646 learner then
   reproduced all six original controls in29.934s; its unchanged q gate rejects.
   Layer21 output relativeL2 grows to0.047, layer25 to0.372 despite much smaller
   current Q/KV drift; layer26 then diverges sharply. This locates amplification,
   not its cause. Prepare passive full attended KV windows at21/25, retaining
   every original60 field hash and the original controls. Global5 reference
   remains held because the paid depth evidence prioritizes local21/25.
   Native full-window capture completed in36.074s with every original control
   and current-field hash unchanged. The first learner wrapper failed before
   GPU on missing argparse globals; the sole binding repair completed in30.117s
   and reproduced all six learner controls and every60 current field.
   Paired retained-input CPU reference screens then completed in0.255s:
   native/learner own-input output relativeL2≈0.16–0.19%, with no declared
   conditional-envelope outliers. Layer25 KV-only substitution changes output
   by34.3%, versus1.21% for Q-only; layer21 KV-only changes4.46% versus0.80% Q-only.
   Past-window KV drift dominates amplification; identify its positions, source
   tokens/cache mapping and first upstream divergence before another model run.
   Retained CPU localization identifies worst layer25 V at position1431, token
   236761, with row relativeL2≈1.585. Both fresh and reused positions differ;
   prefix reuse alone cannot explain this. The passive1430/1431 all60-stage
   native capture passed in36.198s with original current/window hashes,
   q/sampler/hidden/cache and actual token/position/live-slot calibration intact.
   Fresh root checked853 learner pins/213.283MB and admitted the90s paired
   original1646 learner diagnostic. No backward, Adam or new rollout is requested.
   Its inherited821.842MB PM output is separate from128MiB diagnostic payload;
   disk forecast+8GiB headroom was checked before admission.
   The paired learner completed with the original q rejection unchanged. At
   position1431, local layer20 output drift jumps to19.7% while current Q/KV drift
   is≈1.4/1.6%; it grows further upstream of layer25. The layer20 full attended
   window408..1431 has now been captured. Native controls reproduce exactly;
   the paired learner closed naturally in30.064s with the original q rejection.
   Own-input FP32 references pass the declared conditional envelope: native and
   learner output relativeL2≈0.145%, zero outliers. KV-only substitution changes
   output19.18%, versus1.00% Q-only. Represented past-KV drift dominates this
   amplification; locate offending keys on CPU before another model run. This
   does not prove an attention-kernel error or qualify GRPO/speed/quality.
   The original q gate remains rejected, with0 backward/Adam. Diagnostic PM files
   add≈822MB per closed learner;128MiB was a payload reserve, not an aggregate cap.
   No shortened row, manufactured reward/update,
   or inference-component substitution for a complete GRPO cycle.
4. **Small GRPO continuation.** Task46 completed all six original attempts with
   zero rewards, so Adam was correctly skipped. Its current job249.115s excludes
   the earlier failure/regrade/scheduling gap; whole logical-cycle time/MFU is
   unknown. The next canonical TRAIN task is#47 requests_7328. Snapshot/grader,
   exact carried-state and bounded worker/source admission remain prerequisites.
   Its clean snapshot/published-tree check passed, but original reference pytest
   exceeded the wrapper45s cap. No reference grade/reward or empty arm was earned;
   the bounded append-only retry passed in85.786s: reference pytest0,
   empty pytest1, original tests/no exclusions, earned reset reused.
   The fresh47 binder/carry and actual collector/learner routing proof passed.
   Root independently checked502 source pins/1.029GB and unchanged model/adapter
   identities in0.763s. Original reward/q/skip/seeds and consumed31+40+43+46 state
   remain intact. After installation and short diagnostic closures, fresh root
   admission passed and the bounded TRAIN47 full-cycle job was dispatched at
   06:18 IST. All0–5 stay exclusively reserved; actual actorGPU0/learnerGPU2.
   The fresh job closed at06:36 IST in1087.427s: all six original grades are zero,
   so the original zero-variance rule correctly skipped backward/Adam. The actual
   behavior-score comparison has max error0.6985 above the original0.1 limit;
   the clipped/off-policy route does not establish original on-policy equivalence.
   Natural maxcontext5244 fits the32K cap but is not a dense32K workload. Only
   partial actor/learner bandwidth coverage exists; whole-cycle MFU/quality remain
   unknown. Canonical#48 requests_7433 belongs to the protected TEST cluster;
   its preparation stopped before controls/actor/selection artifacts. Select the
   next unchanged eligible TRAIN task, carrying31/40/43/46/47 exactly once and
   preserving original rewards, fresh seeds and genuine-update requirements.
   That task is#49 fastapi_11355. After the separate Unsloth functional pass,
   its controls passed in15.509s: clean original tree, referencepytest0 and
   empty-patchpytest1, no exclusions. No actor or learner ran in these controls.
   Bind their actual receipts before the fresh bounded native continuation.
   The six serial collector phases consumed963.132s (≈89% of whole-job time),
   including generation, tools and grading. The actor already permits six
   concurrent sequences. Prepare a concurrency2 scheduling plan with independent
   seeds/receipts/containers and bounded aggregate host resources; do not label
   collection time as pure inference or infer a speedup from concurrency alone.
5. **Separate Unsloth reference.** The user confirmed official default notebooks
   and datasets as a separate cohort. Keep their default1024/8192 SFT and4096
   GRPO contexts separate from32K adaptations and native SWE/QAT. No official
   large31B GRPO notebook was found; any adaptation must be labeled. The isolated
   package lock is prepared. A removed tiny CPU container proved a private tmpfs
   kernel quota through actual ENOSPC; no packages or models were installed.
   A tiny shared named-tmpfs probe passed: actual ENOSPC at1MiB, two CPU-only
   containers saw identical marker bytes/inode, and the keeper retained them
   after the consumer exited. All probe resources were removed. The12GiB
   shared quota/16GiB CPU keeper and empty isolated venv now passed actual
   runtime checks in0.914s:12GiB filesystem,16GiB cgroup,no extra swap,
   no GPU devices,readonly source mounts and zero installed distributions.
   The first installation correctly rejected a Triton archive hash; the second
   rejected multiple hashes on a selected direct URL before fetching. Exact
   selected original hashes fixed ingress without changing101 package versions.
   Installation3 passed in282.233s, ending06:12 IST: installed inventory matches
   all101 pins and metadata dependency checks pass. Actual shared-quota usage
   5.579GB, peak memory11.434GB, no OOM, no GPU/model/dataset actions.
   The actual CPU compatibility check passed in10.907s: all11 imports, CPU tensor
   VJP and Gemma4 classes, observed RSS909.988MB, no CUDA initialization. This
   does not qualify GPU kernels, Unsloth FastModel loading, training or convergence.
   Prepare a cheap leased GPU readiness check using the installed isolated venv;
   keep default notebooks/datasets as the user's separate baseline. Original RO
   lock35feca... is distinct from effective executed v3 lock1188de...; source review
   verifies both identities and exact101 inventory.
   Do not change the native vLLM environment or download the19GB model
   into the current low-headroom filesystem.
   The official GRPO notebook uses FastVisionModel, load_in_4bit=False and
   fast_inference=False. TRL uses ordinary model.generate when use_vllm=False;
   absent vLLM alone is not a blocker for this reference. The leased import,
   CUDA/BF16 and AdamW8bit ABI screen closed in14.665s before CUDA math/model/data:
   the GPU container started correctly, but trainer import failed on missing weave.
   Installed-source review found the cause: Transformers5.5 availability returns
   a tuple even for return_version=False; TRL0.28 treats the nonempty false tuple
   as true and imports absent optional packages. Prepare an isolated compatibility
   adapter restoring TRL's expected boolean/tuple contract, with retained original
   file/hash and fixture checks; no fake module or native-environment change.
   Then load a labeled read-only local-weight view with exact official sidecars
   and run actual generation/rewards plus a finite, nonzero learner update.
   A tiny optimizer ABI test, global_step alone or zero advantages cannot qualify
   functional GRPO. This short default reference cannot qualify sustained32K MFU.
   The isolated optional-availability repair passed its actual CPU fixtures and
   the second GPU ABI screen. The next real-model functional screen loaded the
   official BF16 model, LoRA and patched Unsloth trainer, then failed before
   rewards/loss/Adam on a string-index TypeError. Retain this26.278s failure and
   inspect its generated trainer and Gemma4 processor sources before retrying.
   Original rewards, dataset,100-step schedule and4096 context remain intact;
   zero genuine updates and no convergence or sustained-utilization claim.
   The source-confirmed text-only processor adapter preserves the actual notebook
   prompt bytes. Append-only functionalv2 passed in142.999s: two scheduledsteps,
   finite nonzero reward advantages/gradients, one genuine effective update at
   LR5e−6/parameterdeltaL2 0.018909. The first LR0 step correctly changed nothing.
   Native actual-q agreement,32K,absolute accuracy and pilot/broader quality stay
   unqualified. Raw trainer rate metrics use configured100steps rather than the
   observed2 and must not be treated as measured throughput.
   The isolated installation is retained by a new CPU-only keeper onCPU41,
   with an explicit7200s lifetime and no GPU devices. The original keeper was
   removed after the new mount preserved its shared quota. Future reference
   workers require new source bindings; old pinned container identities remain
   immutable and cannot be reused as authority for the new keeper.
6. **FlashAttention applicability.** The requested FlashAttention4 paper
   (arXiv2603.05451) reports B200 results, not our RTX5090 measurements. Pinned
   upstream94e22c906678e5483fa0e9e24d8e787bc2c0ed4c has an SM120 path;
   check head dimensions, local-window masks, scale, GQA and backward support.
   FlashAttention2 supports Ada BF16 up to256-wide heads and is relevant to4090
   local attention;512-wide heads need another path. FlashAttention3 targets
   Hopper, absent here. Current FA4 backward excludes SM89 and SM120
   deterministic/custom-score/block-mask modes. Preserve semantics and retained
   FW/VJP inputs, then measure applicable candidates. Source review establishes
   neither a speedup nor numerical/training qualification.
   All60 CuTe package sources are pinned and verified without installing into
   the native environment. SM120 D256 defaults exceed its99KiB shared-memory
   limit. The private launch adapter uses FW64×64 and BW32×32/atom2; source and
   CPU contract checks pass. The actual operation screen closed in19.506s;
   compilation and execution passed, numerical qualification failed. Against
   identical-input FP32, FA4 dQ/dK/dV relativeL2 errors are42.185%/49.404%/4.845%,
   versus native0.265%/0.303%/0.268%. Native also fails the declared coordinate
   bounds. No timing, MFU or training qualification follows from operational
   completion. Audit valid backward layouts before another discriminating screen;
   the64×64/V-in-registers alternative exceeds source-declared shared storage
   and is not ready. FA4 performance and training integration remain held.

## Evidence and next verification

- [SFT operation result](research/baseline32k-large-attention-fused-op-numerical-readout-v2.json)
  and [rejected launch alternatives](research/baseline32k-large-attention-fused-tuning-actual-readout-v1.json).
- [Whole-attention accuracy hold](research/baseline32k-large-attention-fused-op-integration-readout-v1.json);
  historical1924 numerical cohort, separate from current32K performance.
- [Rejected auxiliary observer](research/baseline32k-large-grpo-native-first-layer-readout-v4.json)
  and [calibrated passive K/V witness](research/baseline32k-large-grpo-native-KV-readout-v1.json).
- [Strict event-clock failure](research/baseline32k-SFT600-cupti-event-actual-readout-v2.json)
  and [conservative completion design](research/baseline32k-SFT600-event-envelope-design-v1.json).
- [Small task46 closure](research/baseline32k-small-grpo-task46-cycle11-readout-v1.json).

## Resource and execution rules

Root coordinates fresh admission and dispatch through gpu_queue.py. Every GPU
job has a decision, pinned imports/inputs, retained failures, exclusive all0–5
leases, explicit active UUIDs, memory and wall limits. GPU6 and unrelated services
stay excluded. Owned cards are unavailable even at0% utilization. Check owners,
leases, queue and disk headroom at normal dispatch/completion decisions. Keep the
next bounded job ready before analysing a closure when independent work permits.

CPU preparation is disjoint: root46, large-GRPO45, SFT integration/reference44,
independent observer review43; dashboard47. Do not edit a running worker's imports,
mutate paid compile caches, or compare competing GPU jobs. Retain8GiB disk
headroom. Exact deduplication of closed SFT state replicas reclaimed1.637GB;
all payload hashes/paths and original rank2 canonical inodes remain intact.
Raw gradients were untouched. Proposed reserves are not enforceable aggregate
disk quotas.
Exact closed large-GRPO source-snapshot deduplication additionally reclaimed
3.078GB in2.441s after streaming3.497GB; all original paths and payload hashes
remain. Worker data, PM files, controls, tensors and compile caches were untouched.

Qualification progresses through operation semantics/finite checks, numerical
accuracy and targeted training screens, then matched pilot/broader quality and
time/energy to equivalent quality. Exact hashes diagnose repeatability; they do
not qualify arithmetic-changing training. Reuse represented operands/oracles,
stop slower candidates, and never turn missing evidence into zero or a limit.

The [local dashboard](http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html)
and machine-readable data refresh quietly after completed experiments and
qualification decisions. Keep its four panels minimal. Do not launch training
for dashboard data, enable chat telemetry or alter notification services.
Earlier iteration history is retained in experiment receipts and Git commits;
this file contains only the current plan. The optimization goal is incomplete.
