# Active optimization plan

Updated: 10 October 2026, 02:28 IST. **Focus only on large SFT.**
The original goal remains active; small SFT and both GRPO recipes are parked
at the user's request. Preserve their evidence and prepared experiments.

## Plan → execute → review

1. Rank changes by measured whole-update cost and blocking dependencies.
2. Prepare independent source review, representation design and retained-evidence
   analysis concurrently on bounded CPU resources.
3. Admit a useful bounded experiment with pinned sources, owners and leases.
4. Retain successes and failures; separate numerical, pilot training-quality,
   broader quality and controlled performance qualification.
5. Refresh the quiet local dashboard and revise this plan after decisions.

Root owns GPU admission. Each expensive evaluation must state its decision,
cost and why cheaper evidence is insufficient. Keep running sources stable and
the next useful experiment prepared. Use focused commits for checkpoints.

## Sustainable hardware performance target

Build a hardware-specialized megakernel training path that maximizes sustainable
useful complete-training performance. **There is no fixed MFU threshold.**
Remove avoidable idle time, duplicate work, bytes and synchronization; overlap
necessary transfers only when dependencies and shared hardware permit.
Compare actual operation shapes and precision with measured sustainable compute
and access-pattern bandwidth bounds. Keep the useful FLOP definition, objective,
GPU allocation and quality requirements fixed within each comparison. GPU-busy
percentage or nominal peak alone does not qualify optimal performance.

The current qualified best has six original continuous updates containing
58,910 input / 2,365 supervised tokens, takes120.520 seconds in the training
loop and measures **5.3364% useful MFU** against the nominal dense-BF16 aggregate
reference. Child time is194.034 seconds. Grouped-output reuse improves loop
throughput4.636% and reduces loop board energy10.658% versus the matching fresh
immutable-CPU-layout control126.108 seconds /5.0999% MFU. The prior qualified
best124.768 seconds /5.1547% is a historical absolute reference; do not compound
its earlier percentages with this new paired gain.
Scoped pilot qualification is reused; fresh NLL, broader quality and time to
equivalent quality remain unknown. Historical 2.558% and fresh-control 1.956%
cohorts stay separate; do not compound their gains.

Screen correctness and short performance first. Before an hours-long milestone,
record the productive workload/horizon, quality decision, exclusive allocation,
sources and setup/export allowance. A two-hour GPUs0–5 window costs 12
GPU-hours. Do not repeat a tiny benchmark merely to fill two hours, or dispatch
a long run while short evidence already predicts failure. Longer qualification
must check clocks, thermals, data stalls, cache/allocator lifetime and quality
drift. At least two productive hours of stable performance without unexplained
stalls or memory growth are required. A flat line is not a hardware limit.

Completion also requires representative profiles of complete forward, backward,
communication and optimizer updates; identified causes and measured contribution
for significant delays; numerically and training-quality qualified complete-job
improvement from the megakernel path; defensible sustainable compute/memory/
communication bounds; and quantified remaining gaps with plausible improvements
tested or ruled out. State workload, precision, implementation assumptions and
allocation for any scoped hardware-limit conclusion. Unknowns remain explicit.

BF16 and qualified lower-precision formats are the focus. No new FP64 training
or reference contractions. Preserve useful work rather than increasing reported
utilization through redundant computation. Batch/allocation changes require
honest separate cohorts and equivalent-quality checks.

## Current large-SFT cycle

| Priority | Decision | Evidence / next action |
| --- | --- | --- |
| 1 | Qualify the full strict-attention native/raw trajectory after the matched update1 discrepancy cleared. | The original6 candidate55.062s /11.6804% usefulMFU versus119.858s /5.3659% control is now rejected by the fresh terminal pilot: common-native NLL2.674930 versus2.655449, delta+.019481 and repo-bootstrap upper95+.021517 exceed the original .01 margin. Retain its +117.680% loop throughput and -35.094% board energy as unqualified measurements. Source/lease/state-copy joins pass; finite arrays and matching initial220 adapter bytes do not establish equivalent training. Prepare the smallest common-checkpoint local-gradient diagnostic; do not repeat full training or quality scoring without a new decision. |
| 2 | Retain the qualified grouped-output change and address the larger movement bottleneck. | The operation screen halves full-group GEMMs12→6 and measures +52.77% operation rate. Closed original six-update qualification supports +4.636% loop throughput and -10.658% loop board energy, scoped earned pilot reused. CPU verifier declaration failure is retained; the exact declaration-only adapter passes without rerunning training. The operation gain is not transferred; fresh numerical/NLL, broader quality and long stability remain unknown. |
| 3 | Remove the source-supported attention backward CPU round trips. | All12 current-profile readouts and the small aggregate pass. Actual factory25→22→18→17→9 selects attentionv8: reverse query/head chunks copy gradients to CPU, accumulate gK/gV there and copy back. Rank2 backward has1.945/1.743s GPU-untracked gaps; attribution remains partial. A minimal same-order GPU-accumulation candidate is frozen, with at most126,091,264B added gradient-buffer/cast storage at actualT1924. Capture qualified-native represented QKV/incoming gradients and declare FP32-reference tolerances before an operation screen. Keep this separate from the failed raw base. |
| 4 | Specialize and fuse the measured critical path, then qualify sustained training. | Choose megakernel scheduling/fusion from actual4090/5090 compute, storage and PCIe dependencies after structural bytes are removed. Preserve original continuous Adam updates and assistant-loss objective. Screen operation numerics, then matched complete-training throughput/energy and appropriate quality; reserve two productive hours for a qualified milestone. |

Immutable CPU layout reuse is qualified within its declared scope: fresh matched
useful MFU 1.956% → 5.155%, loop energy down 43.4%. It now costs only
33–40 ms per profiled update. Repeating that host-layout work targets a resolved
bottleneck. The source-bound current-cache profile and CPU attribution closed
successfully; profiled updates take 22.724–22.788 seconds. Compute unions are
6.28–10.59 seconds, NCCL unions 11.11–19.27 seconds, and native-preparation GPU
unions 4.98–5.92 seconds. These overlap. NCCL residence includes waits; it is
not wire bandwidth. GPU clock calibration, DRAM/PCIe rates and complete causal
attribution remain unknown.

All 240 prepared groups require 15.400 GiB per rank. Adding them beside the
current dense learner projects about 29.90–29.97 GiB allocated, before staging
and reserve, and exceeds the 22 GiB envelopes on the 4090 ranks. Full packed
residency beside unchanged dense FSDP is held. The structural route must remove
the dense frozen owner as well as preserve its input VJP. Cache lifetime alone
cannot do that. This planning rejection does not prove a hardware limit.

## Resource and evidence rules

- GPUs0–5 only; GPU6 and unrelated services remain excluded. Low utilization
  does not free an owned card. Check the local lease-aware queue at dispatch
  and completion decisions.
- Full six-GPU performance comparisons exclude other GPU experiments and
  substantial CPU/storage work. Root coordinates bounded CPU44/45/46 analyses;
  root and quiet dashboard metadata use CPU47.
- The raw pair closed at21:58:03 IST and complete profile at22:13:22 IST.
  All12 traces cover all update phases; unions overlap and do not quantify
  removable critical-path time. CPU array screening took12.63s. The common-native
  saved-adapter scorer closed at23:04:42 IST with zero training updates; actual
  CPU pilot rejection closed at23:08:38 IST. The separate generic GPU-activation
  warmup/reset+original-update1 fit closed at23:05:39 IST; actual CPU readout
  passes all six source/lease/memory/cleanup/220-adapter/880-state/header gates
  and exactly1320 Adam-step1 scalars (5280B). This is first-update fit only.
  This fit does not remove attentionv8's explicit CPU gradient accumulation and
  cannot qualify quality, full-six-update memory or speed. CPU43 prepares the
  rejection diagnostic; CPU42 prepares qualified-native attention fixtures;
  combine compatible capture hooks in one bounded original-update1 pair after
  source review. CPU45 prepares the dashboard's linked pilot rejection.
  At23:15 IST the queue reports GPUs0–5 free from
  training owners/leases, no running/pending job and no ready admitted work.
  The scheduling gap is preparation after a failed quality decision, not a
  hardware limit or active GPU work. Preserve failures and frozen sources.
- The combined diagnostic retained a completed raw update1 child, but its
  native observer failed checkpoint bookkeeping: the finite checks recorded
  extra saved tensors. A CPU checkpoint reproduction confirmed that `no_grad`
  observation fixes this without changing gradients. Only the native capture
  was repeated; its repaired outer job closed C0 at23:58:33 IST, with both
  rank1 attention fixtures and all six observer-cleanup records.
- The separately admitted CPU43 reader closed C0 at00:03:52 IST in3.12s,
  reading774,298,944B once within its1GiB budget. Both original update1 children,
  initial220 adapters, masks, leases, state geometry and observer cleanup join.
  Local LoRA-B differences already occur before FSDP reduction. This locates
  the boundary; it does not identify an erroneous operator or establish
  absolute numerical accuracy. The raw terminal pilot remains rejected.
- The native attention operation uses these represented inputs and a declared
  independent FP32 reference. Frozen operationV1 remains held for its zero-ULP
  verifier defect; V2 fixes it but is held by recorded `position_ids` metadata.
  A minimal source-joined V3 must prove this keyword is ignored at the native
  attention boundary, preserve the metadata and retain every numerical gate.
  No new training capture is needed. Operation budget: one matching GPU1,
  worker180s/queue210s, RAM4GiB, allocator3GiB, references512MiB. Full training
  remains dependent on numerical qualification and actual source admission.
- Actual operationV3 closed C1 at00:13:54 IST in10.45s. Both local/global
  cases and reusable FP32 references were retained. Source, represented-input,
  lease and cleanup joins pass; owned allocator returns0→0, peak2.309GB.
  Native and candidate Y/gK/gV repeat and paired comparisons are exact, but
  gQ repeats vary in the second query chunk and both implementations fail the
  declared absolute/reference and zero-row screens. This does not attribute
  the failure to GPU accumulation. The conditional training entry remains
  held. Next: isolate native backward determinism and reference outliers on
  these retained inputs without changing tolerances or repeating training.
- The native-only localization's actual root CPU admission caught a string
  passed to the inherited Path-only plan loader before any GPU dispatch.
  Preserve that failed V2 admission; V3 changes only the Path conversion and
  immutable namespace. Root must execute full actual admission before enqueue.
  The bounded diagnostic reuses both represented fixtures and FP32 references:
  one GPU1, worker60s/queue90s, RAM4GiB, allocator3GiB, scalar report1MiB.
  Its completion alone cannot qualify numerical accuracy or training quality.
- Actual localizationV3 closed C0 at00:48:01 IST in10.42s with flags restored
  and owned allocator0→0. Strict repeats are exact for all four components in
  both cases; default gQ repeats vary. Shared absolute-reference and exact-zero
  failures persist, including the isolated one-key case. Retain this separation:
  strict determinism does not repair those errors and its timings are diagnostic.
  Prepare a strict paired residency comparison on the retained inputs to test
  the accumulation change separately; full training remains held.
- The q59/q58 observer's tiny BF16 CPU checkpoint proof passed with identical
  outputs/gradients and saved-tensor counts, two original VJP calls and complete
  restoration. Actual CUDA geometry and fixture admission remain held. Earlier
  attention fixtures contain rank1 layers1/5, so cannot reconstruct the missing
  rank3 layers58/59 projection inputs. Prepare one qualified-native update1
  fixture, followed by a common-input operation replay; no raw training repeat.
- The strict paired residency diagnostic closed C0 at01:07:39 IST in13.21s.
  All native/candidate repeats and pairs are exact for Y/gQ/gK/gV on both
  retained cases. Shared absolute-reference failures remain, so no numerical,
  training-quality or performance promotion. Preserve the original output-path
  mistake and relocation receipt; the scalar report was copied byte-for-byte
  into its closed job without rerunning GPU work or rewriting source/receipts.
- Native q59 fixtureV1 stopped before launching training: root added an extra
  source pin beyond the controller's exact registry. Namespace-only V2 with
  the corrected manifest closed C0 at01:10:23 IST in105.79s. Four complete
  q59/q58 chunk records contain498,407,888B of represented BF16 observations.
  CPU metadata/header/Adam-step/source/lease/cleanup qualification comes first.
  The next common-input VJP diagnostic must bind the actual V2 entry rather
  than a historical V1 dependency, preserve real incoming strides/offsets,
  verify full reconstructed W equality and execute original BF16 matmuls.
  Source-contract flags and directly observed flags remain distinct; capture
  CUBLAS environment and second-chunk original W layout are unknown.
- The actual same-input VJPV2 diagnostic closed C0 at01:22:19 IST in4.85s.
  Both full q59/q58 reconstructed weights match the retained native weights;
  repeats, native/raw pairs and captured-native gradient replays are exact for
  all four chunks. All16 original BF16 matmuls completed with allocator0→0,
  peak661,796,352B. The q59 first1024 gradient norm is zero, so its exact result
  is scoped accordingly. There is no local decoder/GEMM difference on these
  inputs; the broader raw training-quality cause remains unknown.
- Next decision: compare actual raw projection inputs/LoRA intermediates and
  incoming gradients with the earned native fixture using one raw-only update1;
  no native training repeat. In parallel audit retained native-to-native
  variability and prepare a bounded q58 actual-shape compute reference. The
  rejected raw profile identifies Marlin as the largest visible compute kernel;
  dense input-VJP ownership and qualified-native removable time remain unknown.
  A short phase calibration cannot establish whole-training speed or a limit.
- Retained native update1 metadata joins match all242 common source pins,
  initial220 adapters, reset/Adam1 and batch0. All six forward losses match
  exactly, while reduced gradient norm changes4.773644→4.705159, or−1.43464%.
  Different observers mean these are two native observations, not a controlled
  repeatability distribution; this cannot excuse the raw pilot failure.
  The raw-only counterpart source is frozen for independent source/queue
  review. A short actualq58 BF16 compute calibration has passed root's real
  admission and concrete-output check, held until the fullsix capture closes.
- The short q58 BF16 compute reference closed C0 at01:39:49 IST. Three
  regular cuBLAS batches achieved137.800 TFLOP/s, or83.4% of the nominal
  shape proxy, over2.639 event seconds. This is a short operation reference,
  not whole-training MFU, measured DRAM bandwidth or a sustainable ceiling.
  It ran before the still-unready fullsix capture; the scheduling decision is
  retained and there was no overlapping GPU work.
- Raw-only counterpart capture closed C0 at01:42:35 IST in46.14s. The actual
  CPU metadata/headers/1320 Adam-step gate passed, including all six source,
  lease, checkpoint, initial220 and cleanup joins. Independent paired-value
  analysis then read996,815,776B exactly once in2.02s, with full-file and
  represented-tensor hashes and finite checks. All16 forward boundaries and
  six first-chunk gradient observations match. Tail201 incoming gradients
  differ: q59 has10 changed BF16 coordinates across8 rows, relativeL2
  8.5169e-6; q58 has17,602 across14 rows, relativeL2 .00142287. This locates
  an upstream backward difference; the frozen VJP sees different inputs.
  The raw terminal quality pilot remains rejected.
- A6,291,456B selected native-state check completed in0.117s: q58/q59 B
  parameters and Adam first moments vary between the retained native runs.
  These post-reduction/clipping states do not prove independent local errors
  or define a same-observer repeat distribution. No quality waiver follows.
- Previous decision: a scoped strict-attention-backward native/raw counterpart
  using matching observers and one original update per arm. Source design
  brackets only the existing attention autograd call and restores deterministic
  flags before linear cuBLAS. Implementation, admission and actual mixed-GPU
  support are held. Existing absolute-reference failures remain unchanged;
  the singleton cancellation audit supplies no retrospective tolerance pass.
- Parked recipes receive no new preparation or dispatch. Their existing results
  and held packets remain available for a later user-directed resumption.
- Keep provisional/rejected points and incompatible baselines separate. Missing
  measurements remain unknown. Board power includes device waits and excludes
  host/PSU energy; report its scope.
- The existing four-panel dashboard remains local and quiet. Reuse receipts,
  refresh after decisions, and never rerun training for dashboard population.
  Do not enable chat telemetry or the GPU notification service.
- Retain pinned historical implementations and failures. Cleanup only within
  the requested scope; remove tests only with preserved meaningful coverage.

Evidence and current status: `../results/training_perf/optimization-stage-status.json`.
[Open progress in the browser](http://127.0.0.1:8878/benchmarks/results/training_perf/improvement_timeline.html).

- Scoped strict native/raw update1 captures closed C0 at02:19:32/02:23:05 IST.
  Actual all-six source/lease/commoninitial220/Adam/header/observer/owner cleanup
  eligibility passes; each rank restores960warmup+960productive regions and120
  complete backwards. One CPU pass996,815,776B/1.924s verifies all28 observed
  finiteBF16 boundaries exact; all6 reduced/clipped gradient digests and global
  norm4.715810000821177 match. This removes the observed discrepancy in this
  matched strict cohort, not absolute numerical failures or the rejected old
  raw pilot. Instrumented job times148.557/85.875s do not qualify performance.
  CPU43 prepares the full original6 strict native/raw trajectory and fresh
  terminal pilot; root owns source/cost review and actual queue admission.
- Local Q/V forward sibling reuse is source-feasible with at most15,761,408B
  selectedV output atT1924. K uses whole-input geometry; global attention has
  no separateV; backward checkpoint recomputation remains unchanged. The
  source-only20% localQKV row-work reduction has unknown whole-training gain.
  Actual alias/checkpoint/retained-byte/owned-cost screens are pending.
- The quiet dashboard refreshed at02:26:43 IST: all4 panels have489 actual
  date points;1427 unique point/new-evidence links returnHTTP200. Renderer and
  builder remain unchanged. Current qualifiedMFU5.3364% and rejected11.6804%
  remain separate; no strict diagnostic promotion or hardware-limit claim.
