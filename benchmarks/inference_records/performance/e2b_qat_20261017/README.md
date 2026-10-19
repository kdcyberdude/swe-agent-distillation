# E2B QAT: concurrent official ADK inference

The [native P16384 screen](preparation/prefill16384_v502_cache/RESULTS.md) sets
the audited short best at45.1827–45.6366% useful MFU over120seconds, with
89,088.34uncached prefill/16,293.98sampled output tokens/s,2,892.69W,347.12kJ
and1,879.52/635.69GB/s DRAM read/write. Independent CPU closure verifies819pins,
21hardware artifacts, all actual native-budget startup/CLI arguments and all-six
work conservation, retaining1,710attempts/3,420snapshots. Campaign and measured
context/task errors are zero; no preemption occurs. The14Kstate stays unchanged.
This exceeds the prior [P8192screen](preparation/shared_git_loaded_v504/RESULTS.md),
but dynamic trajectories do not establish a causal or equivalent-work speedup.
The600second/all-ten-minute>50% milestone, useful full32K occupancy, zero-loss
task quality and equivalent-quality whole-job time/energy remain unqualified.

The [native graph coverage audit](preparation/graph_coverage_v502_cache/README.md)
passes four CPU regressions and conserves the control's useful work. On the three
5090 ranks, 91–100% of steps without committed prefill have admitted token counts
above the recorded 512-token graph limit. This is a source-derived compatibility
bound, not a replay trace or recoverable-time estimate. The
[640-token graph candidate](preparation/graph640_v502_cache/README.md) preserves
all 57 existing sizes and adds 640, with 859 source pins and unchanged executable
sources, precision, task and quality guards. Extra graph memory and padding may
outweigh replay savings; the older GPU-ngram 640 failure remains retained. No GPU
gain, quality qualification or sustained milestone is inferred from this audit.

That screen is now invalid: host descriptor exhaustion prevented 125 actor lanes
from initializing in the first 0.162 seconds. Its 40.54–40.78% partial-work result
cannot isolate graph performance. A [separate failure closure](preparation/graph640_v502_cache/failure_closure_job.json)
preserves partial and empty attempts. The [bounded host admission wrapper](preparation/fd_admission_v502_cache/README.md)
passes four CPU regressions, including real EMFILE reproduction and complete
descriptor closure. It sets only a future worker's soft limit to 4096; queue,
host and container settings and all model/quality/error guards are unchanged.

The [exact native descriptor check](preparation/graph_descriptor_v502_cache/README.md)
passes all 128 simulated uniform MTP4 request counts and negative dispatch cases:
adding one capture-list entry can add two FULL descriptors and one PIECEWISE
descriptor. This is conditional CPU dispatch evidence, not observed replay or
memory cost. The [original quality-pattern diagnostic](preparation/quality_patterns_v502_cache/README.md)
preserves all 1,501 paired scores and the zero-margin inconclusive verdict.
Twenty-five of 31 losses change natural stopping to length termination; 15 of
26 gains change in the opposite direction. These descriptive strata neither
isolate a kernel effect nor establish quality equivalence.

The [exact scheduled-budget audit](preparation/scheduled_budget_v502_cache/README.md)
passes12native-hook/negative regressions and conserves all prior useful work.
Cap-bound steps carry53.02–73.41% of4090useful FLOPs in the prior P8192screen. The
[P16384candidate](preparation/prefill16384_v502_cache/README.md) therefore freezes
one native scheduling change with819pins, exact configuration inversion and
unchanged executable/preload sources, inputs and initial state. The original
capacity/preemption/context/error/quality guards remain; its terminal result
above passes the original short-screen gate. The [pinned reduction-source check](preparation/marlin_reduction_source_v502_cache/README.md)
finds atomic reduction already default-disabled and FP32 reduction preserved;
no precision flag is changed or quality result inferred.

The [combined P16384 cache screen](preparation/shared_git_combined_P16384_loaded_v520/RESULTS.md)
closes at 42.8788–43.4538% useful MFU, below the native control. Independent CPU523
verifies 877 source pins, 21 hardware artifacts, all-six work totals, all 129 unchanged
cache inputs and 256 unchanged Git seed files. All 1,681 attempts and 3,362 snapshots
are retained, including 40,018 byte-verified Git evidence files. No campaign or measured
context/task errors occur. The cache remains unpromoted. Standalone CPU setup savings
do not establish loaded inference gains; different query histories and higher observed
some-I/O pressure prevent assigning a single cause to the lower result.

The [native hybrid-capacity source check](preparation/native_hybrid_capacity_v525/RESULTS.md)
executes six exact installed methods without Torch or a GPU. In PP1/async/V2, the
worst-case sliding reservation already reaches the context cap at a 16K batch-token
budget. This did not establish actual GPU memory headroom. The [P32768 screen](preparation/native_prefill32768_v527/RESULTS.md)
now exits0 but fails the original work-ledger validity gate with 149 invalid request
observations. Its 48.84–49.21% runner values are unqualified partial-work estimates,
not a new best. Terminal native counters show seven cumulative preemptions, all on
4090 ranks2/3/4; they include warmup. The unchanged positive audit fails its original
validity assertion. Separate CPU532 closes the rejection with871pins/21hardware
artifacts and retains1,611attempts/3,222snapshots; all38,278indexed evidence files
are byte-exact in commit4c34e268789. All149invalid observations occur on ranks3/4,
whose interior KV peaks99.95/99.82%. No invalid or recomputed work is credited.
The native P16384 best remains45.18–45.64%.

The [installed memory-source check](preparation/native_memory_source_v534/README.md)
preserves native startup rejection and graph/non-KV deductions. The
[memory98 proposal](preparation/native_prefill32768_mem98_v535/README.md) was
withdrawn before launch to add the tested4096host-descriptor bound. Its
[replacement](preparation/native_prefill32768_mem98_fd_v541/RESULTS.md) exits1
after88.51seconds: native5090startup guards reject0.98onranks0/5. There are no
actor attempts or inference metrics. All973queued pins/394unique source snapshots
and418archived files are byte-exact in commite7cc61dfff2. The original guard remains.
Physical-total scalar fixtures do not substitute for actual native free-memory
snapshots. The [memory97 candidate](preparation/native_prefill32768_mem97_fd_v550/README.md)
uses conservative rounding of those observed startup bounds, with1016pins and
34unchanged frozen helpers. It now exits0 in868.60seconds but fails the original
work ledger with383invalid observations. Its45.54–46.04%partial estimates are
unqualified; terminal native counters show four cumulative4090preemptions.
All six workers admit0.97; this loaded result remains rejected. The original
positive audit entrypoint preparation error is preserved. Corrected CPU558fails
its unchanged positive validity assertion. Separate forensic CPU560passes,
verifying1,016source pins/21hardware artifacts and retaining1,651completed and
partial attempts/3,302snapshots. Its383invalid observations concern four unique
IDs, all on4090ranks2/3; no positive conservation or qualification is inferred.
All39,726indexed evidence files are byte-exact in commitab866b4c316, including
39,222external snapshot files and the frozen source archive; see the
[Git coverage proof](preparation/native_prefill32768_mem97_fd_v550/evidence_git_coverage_v563.json).
See the [closed result](preparation/native_prefill32768_mem97_fd_v550/RESULTS.md).
The [native KV pool reconstruction](preparation/native_KV_pool_v555/README.md)
resolves actual per-engine pools from native DP summation and usage fractions:
the memory95/P32768run allocates about12.1%fewer blocks on4090and6.5–6.7%fewer on5090
than the memory95/P16384control. The [memory97extension](preparation/native_KV_pool_v555/memory97_capacity_v567.json)
uniquely resolves82,751blocks on each4090, still6.34%fewer than the valid control.
Shared cache labels describe a DP total, not equal per-rank headroom; no causal
or future-memory-safety claim follows. The
[current-control5second trace](preparation/native_P16384_nsys5_fd_v546/README.md)
finishes terminal0/no-timeout with an originally valid120second ledger. Its exact
871-pin prepared manifest matches shared admission, preventing a duplicate job.
The five-second database passes clock/schema/all-six identity preflight; independent
CPU work/correlation/retention readout is queued. This bounded diagnostic preserves
model arithmetic and supplies no performance or quality promotion.

The [quality source bridge](preparation/quality_source_bridge_v530/source_bridge.json)
confirms the same image/checkpoint/assistant specifications and all 13 target compute,
attention and MTP helper hashes as the latest full functional study. Source identity
does not establish current quality: the original zero-margin simultaneous quality
verdict remains inconclusive, and the native budget changes batch shapes. Sustained
>50%, useful near-full32K work and zero-loss task quality remain unverified. Earlier
entries retain their original state receipts; consult the queue for current owners.

The [private snapshot-cache serving screen](preparation/snapshot_cached_v500/RESULTS.md)
closes at33.75–33.87% useful MFU with zero measured context/task failures.
Independent CPU closure verifies all831source pins,21hardware artifacts and
all-six work totals, retaining1,464attempts/2,928snapshots. All1,091completed
first extractions use private cache copies, including166fully contained in
measurement; none falls back. Nevertheless, measured extraction median remains
7.35seconds and host some-I/O pressure57.81%. The isolated3.521× CPU extraction
ratio does not carry into a serving-performance improvement. This candidate is
retained without promotion. The [shared-Git screen](preparation/shared_git_loaded_v504/RESULTS.md)
is the best audited short result at39.97–40.28% useful MFU. Sustained>50%, useful
full32K occupancy and zero-loss task quality remain unverified.

The [loaded setup-stage diagnostic](preparation/loaded_setup_profile_v484/README.md)
closes with exit0 after825.07seconds, using the same model/actor workload after
four CPU regressions and two real native-image async setup forks pass. Its
runner reports32.72–32.82% useful MFU,57.3K prefill/16.0K sampled tok/s,2.52kW
and1,769/453GB/s DRAM read/write, with one measured context failure. It is not
a new best or an observer-overhead measurement. Independent metrics and stage
accounting now pass. CPU489 locates the large setup span in snapshot extraction
(7.54seconds median wall/0.62seconds CPU), versus0.37seconds for baseline Git
and0.0075seconds for the complete-gate gap/observer residual. Cohorts differ;
these medians are not additive or a speedup forecast. A bounded
[private-clone capability check](preparation/extraction_feasibility_v491/README.md)
closes: Alex's ext4 rejects an explicit reflink with `Operation not supported`.
The next admission targets a read-only snapshot cache with fully private
copies and native setup byte/metadata/isolation checks; no cache or speedup is
promoted yet.
Closed CPU478/479 verifies
the restored screen's736pins,21hardware artifacts,1,507attempts and all-six work
totals. CPU482 finds setup16 slots98.0%busy but median holds9.35seconds, versus
the historical8-slot4.33seconds; host some-I/O pressure is56.28%. This supports
measuring native stage costs before another concurrency/cache change, without
claiming a causal I/O explanation. The [acceptance audit](preparation/mtp_acceptance_v483/README.md)
also closes all-four-position counters on six ranks; its deeper-draft scenario
is conditional, not a performance forecast or serving change.

After the user-authorized historical artifact cleanup, the
[restored setup16 screen](preparation/host_supply_restored_v476/README.md)
closes with exit0 after818.15seconds using the original model/actor policy,
480seconds warmup and120seconds measurement. The runner reports34.08–34.35%
useful MFU,59.2K uncached prefill tok/s,17.4K sampled tok/s,2.60kW and aggregate
DRAM read/write1,893/471GB/s. Two measured context failures reject a clean
short-screen qualification. The rebuilt native pip seed passes the original
source/bytecode/isolation checks and actual preload/two-fork witness. The
independent work/energy/bandwidth/context and setup-supply audits now pass;
the context/error qualification remains failed. This is not a new best or
causal speedup.

The [shared-model graph diagnostic](preparation/shared_KV_graphs_v466/README.md)
has closed with the original exact token gate failing. Native-before/after
controls themselves match0/24 requests despite using one loaded model/cache
pool. Actual alternate-graph replay and restoration pass, but no split2 speed
or quality result is attributable. CPU475 independently preserves this failure.
Best audited short useful MFU remains36.45–36.51%; sustained>50% and zero-loss
task quality remain unverified. Earlier admission and raw-retention statements
below are historical receipts; the19October cleanup report records retired
raw artifacts and supersedes the old disk blockers.

The [native draw reconstruction](preparation/sampling_replay_v469/README.md)
reproduces20/20captured first-divergent tokens across10native cases using the
same prefix, position, seed and one-hot proposal. CPU470 exits0 in2.05seconds
after six PRNG regressions, including three official integer known answers.
In case0, a0.125raw BF16 logit change flips the winner under the same draw.
This supports upstream-logit sensitivity; it is not a bitwise GPU sampler
proof, kernel attribution or quality-loss verdict. All23pins, original phase
metadata, receipts and inputs are verified/retained. The shared-model graph
comparison remains unqueued: Alex has19.89GiB free at15:18UTC, below its
unchanged20GiBguard. Best short useful MFU remains36.45–36.51%; sustained>50%
and zero-loss task quality remain unverified.

The [native sampling audit](preparation/native_sampling_v460/README.md) closes
two fresh native engines and independently verifies240replies and200source
pins. Active GPU/CPU parameters agree with seed42, temperature0.2/top-p0.95,
and sampled IDs agree with client histories. All454matched-prefix target-logit
rows differ, including the last prompt row before the first stochastic draw
(normalized RMS1.48%). This moves the investigation before sampling but does
not identify a kernel or prove identical cached K/V bytes. No quality or
performance result is promoted. The prepared
[shared-model graph comparison](preparation/shared_KV_graphs_v466/README.md)
passes10CPU tests and a pinned-image installer check; GPU admission awaits
the unchanged20GiB Alex guard (19.92GiB free at15:05UTC).

The [small-batch q5 investigation](preparation/query5_small_batch_v451/README.md)
finds the retained split2 path1.41x faster at24near32Kcontexts; M32 regresses.
Independent CPU454 verifies9.83million output values against fresh original
FP64 rows and rederives all operation timings. The static full-graph model
pair456/457 then passes each engine's repeat checks, but independent CPU458
rejects across-engine output parity: only3/72post-primer requests match, despite
all240reply/ledger and physical-page checks passing. Raw generation/target
ratios1.097/1.191 remain unqualified. Separate native449/456 controls also differ
on21/24requests; the sampling audit above finds target-logit differences before
the first draw despite matching actual sampling parameters. No serving policy
or quality gate is promoted. All failures and source
snapshots remain retained; the best short ADK MFU stays36.45–36.51%, with
sustained>50% and zero-loss quality unproven.

The [native MTP4 phase investigation](preparation/mtp_phase_v442/README.md)
now closes a primed24-private-context near32K diagnostic: GPU449 exits0 after
219.00seconds; independent CPU450 verifies74pins and all120responses in2.04seconds.
All three control/profile/control token arrays match, with disjoint physical
full-prefix page sets. On37 full-batch decode frames, target/proposer/head-verifier
main-stream shares are73.77/21.14/4.96%; full target and fused full draft CUDA
graphs are already active. These spans include submission gaps and are not
removable time or useful MFU. The64-context capacity failure and unprimed
23/24 native-repeat mismatch remain retained and rejected. No serving policy,
quality margin, throughput, power or bandwidth result changes. The best short
ADK MFU remains36.45–36.51%; sustained>50% and zero-loss quality stay open.

The [near32K attention counter investigation](preparation/attention_counters_v436/README.md)
closes14operation cases/16kernels with23.33million saved output values checked
against original FP64 references. Native q1 reaches about96% DRAM throughput on
both cards; current5090 M32 q5 at80contexts reaches92%. M32 lowers L2 requests
while DRAM reads already approach one ideal KV scan. The4090/80-context regression
remains, so current guards stay. The [exact native MTP source review](preparation/mtp_depth_source_v441/README.md)
finds fused multi-step drafting already selected by the Gemma4 source condition;
actual proposer/target phase costs should precede deeper-draft work. No serving
setting, accuracy margin or useful-MFU result changes. The best short screen
remains36.45–36.51%; sustained>50% and zero-loss quality remain unqualified.

The [native projection counter investigation](preparation/marlin_counters_v429/README.md)
now closes24operation cases and66kernels across5090/4090, with unchanged QAT/BF16/
FP32 arithmetic and independently rederived original FP64 gates. Large8192-row
5090 projections show81.28–97.32% tensor activity and4.48–10.12% DRAM throughput;
Ada's architecture-dependent41.15–47.64% tensor activity is not a comparable
MFU or removable-time fraction. This weakens a DRAM-only projection bottleneck
hypothesis without establishing a hardware ceiling. Original GPU430 CSV-reader
and CPU431/432 closure failures remain retained; CPU433/435 pass and GPU434
closes cleanly. No new serving policy, throughput, power, quality or sustained
MFU result follows. The best short ADK result remains36.45–36.51%, and the
pending one-run scratch-placement exception still blocks the prepared host screen.

Admission remains blocked at2026-10-19,11:38UTC: `/alex` has52.71GiB free
against the unchanged64GiB startup guard. The approved226-cache cleanup is
complete. The queue is idle, all693GPU-manifest and33prepared-source pins
validate, and the732-pin independent closure is prepared. The persistent
system-disk runtime is uncreated and unqueued pending the existing explicit
[placement exception](preparation/scratch_placement_v423/README.md) to the root
AGENTS.md `/alex` rule. No additional deletion or guard reduction is authorized.

The [closed-run window analysis](preparation/window_frontier_v426/README.md)
finds no verified >50%burst in V312. All twelve aligned10second upper bounds
are below42.27%. Its strongest5second window by lower bound measures44.00–46.64%, with85,892
prefill/13,080sampled tok/s,2,837W and1,605/543GB/s DRAM read/write over that same
interval. CPU426/427 exit0 after7.82/2.04seconds, preserve original120second
totals, and verify all selected hardware coverage. Five boundary regressions
pass. Workload mix varies across windows, and running-count correlation alone
does not identify a cause or hardware ceiling. No new inference, quality or
sustained MFU qualification follows.

The [full current-target functional check](preparation/quality_MTP4_M32_query5_v411/README.md)
is complete: GPU412 exits0 after222.26seconds and independent CPU413 exits0
after2.66seconds. All1,501original examples and740source pins validate.
Scores are1,081/1,319GSM8K,117/164HumanEval and18/18retrieval, versus
1,088/115/18reference correct. The aggregate is1,216versus1,221, a−0.333pp
observed difference with95%paired interval[−1.341,+0.671]pp. The original
zero-margin simultaneous quality verdict is **inconclusive**, not a pass or
proof of degradation. This functional cohort establishes neither ADK task
accuracy nor sustained MFU; it creates no ADK workspaces.

The user-approved [V419 cleanup](preparation/setup_supply_v391/cache_cleanup_execution_v419.json)
removes exactly226listed generated cache directories and reclaims35.95GiB.
Literal paths/inodes and live mount exclusion pass; all other artifacts and
both disk guards remain. Post-cleanup free space is54.72GiB, below the64GiB
startup requirement. V402's690source pins still validate, but it is not
enqueued. The56previously excluded cache directories total only0.027GiB;
deleting those cannot resolve admission and none is deleted.

A [placement-only alternative](preparation/scratch_placement_v423/README.md)
is prepared, with all model/workload settings and both disk guards preserved.
It proposes one persistent system-disk runtime namespace where602.81GiB is
free, followed by permanent metric retention on `/alex` and in Git. The root
AGENTS.md `/alex` placement rule requires an explicit user exception before
materialization or enqueue; neither has happened.

The [BF16 cache graph follow-up](preparation/bf16_graph_v406/README.md) is also
closed and rejected. GPU409 passes30operation numerical/finite/graph cases
after42.83seconds; independent V410 verifies21pins and recomputes60timing ratios.
No matrix at320/512/640rows gains1.20× in both warm and evicted states. Several
QKV/down projections regress, so neither4090nor whole-model follow-up is
admitted. The failed pre-CUDA scratch-path check, two passing CPU regressions,
both queue snapshots and raw outputs remain retained. No serving policy or
MFU/quality claim changes; V402still awaits scratch admission.

Current dispatch status (2026-10-19): the
[native setup supply/bootstrap investigation](preparation/setup_supply_v391/README.md)
qualifies a separate CPU-side bootstrap candidate. The actual-image
native/seeded/native gate matches all nine private environments, package/CLI
behavior and mutation isolation; startup medians fall from1.60s to0.29s.
The independent audit verifies4,950full bytecode signatures, including nested
filenames and exception tables. Actual frozen ADK preload and two setup forks
pass CPU400 after preserving a fixture UID failure and a Docker EOF interruption.
V402 is prepared with the same model/actor policy, private read-only pip seed,
setup16 and matching26CPU quota; all690pins validate. It is not enqueued because
scratch is below the original64GiB startup guard, including after the approved
35.95GiB cache cleanup described above.
No new GPU throughput, power/bandwidth, task-quality or sustained MFU claim follows;
the best short ADK MFU remains36.45–36.51% and the >50% goal stays open.

Earlier dispatch status (2026-10-19,08:14UTC): the
[precision-preserving bulk-copy projection experiment](preparation/marlin_bulk_v380/README.md)
is rejected after actual GPU387 and independent CPU388 validation. All12full
bulk outputs match their compiled original-copy control word-for-word; all36
FP64 and24candidate/native gates pass. At M8192, graph native/bulk ratios are
0.842–1.000 and compiled-control/bulk ratios0.971–0.990 across the six matrices
and both cache states: the new copy path is slower. All82GPU pins,98CPU pins,
successful and failed compiler attempts, result bytes and independent timing
readouts remain retained. No geometry sweep, serving change or MFU claim follows.
The best audited short ADK MFU remains36.45–36.51%; the >50% goal stays open.

[V390's closed-run supply/memory analysis](preparation/host_supply_v390/README.md)
finds median running batches of41–76.5 per engine under the128ceiling, median
waiting queues of zero and no interior preemption increments in V312. P95KV
usage is20–32% on5090s and47–56% on4090s. Host memory is split between89.86GiB
anonymous and85.88GiB file sample medians, with9.56GiB dirty pages; the file
portion is not all freely reclaimable. This supports a bounded investigation
of actual supplied concurrency/tool latency and per-actor footprint, without
assuming that a larger batch will fit or preserve performance/quality.

Earlier dispatch status (2026-10-19,07:32UTC): both matched fast-prefill
timing screens V374 pass (197.23seconds on5090,159.75seconds on4090).
[V375 retains/audits](preparation/fast_prefill_model_v364/closed_audit_v375.json)
all138source pins per job and full native/fast/native outputs. The
[independent V376 timing audit](preparation/fast_prefill_model_v364/timing_audit_v376.json)
recomputes all48raw group repetitions, excluding12warmups. Outputs, stops
and actual cache work match throughout. Cold-group wall speedups are1.134–1.147
on5090 and1.241–1.351 on4090 versus the two native controls. Cold128 native
prefill intervals fall from370–371ms to157ms on5090 and509–512ms to208ms
on4090. Cached-group wall gains are only1–4%. These eager controls use the
original12,120-token actor prompt, not full32K occupancy or production B128.
No same-window power/bandwidth, useful-FLOP or task-quality gate is established.
The strict serving observer still rejects fast-prefill; skipped work receives
no credit. The best ADK MFU remains36.45%, and the >50% goal remains open.

The [V377 closed-ledger geometry](preparation/speculation_geometry_v377.json)
finds32–36%uncredited scheduled slots in decode-only steps and8–12%overall.
These slots are not physical rejected-query counts, draft acceptance or a
weighted-FLOP ceiling. Native batch-dependent speculation also disables itself
at DP>1 in the pinned config, so merely enabling that option would not test a
new production policy. The [V378 source investigation](preparation/emmy_source_v378/README.md)
instead considers precision-preserving transport for the measured projection
bottleneck. Nine pinned public files are retained and statically inspected;
no compiler or replacement kernel is installed or run.

Earlier dispatch status (2026-10-19,07:22UTC): both
[fast-prefill/MTP model checks](preparation/fast_prefill_model_v364/README.md)
pass V371 after175.27seconds on5090 and140.26seconds on4090. The
[independent V372 audit](preparation/fast_prefill_model_v364/closed_audit_v372.json)
verifies all131source pins per architecture, all three five-response phases,
native repetition and candidate output/stop equality. Three real prefill
selections reduce12,344input rows to6cross-decoder rows on each architecture;
other native forward calls remain outside these selection counters. This is
compatibility evidence, with no timing, task-quality or useful-work claim.
Both V368 failures and their partial native-control outputs remain retained. The first
local error is in the new read-only observer: native autotuning permits
`num_logits_indices=None`. Its successful native forward must not receive
selected-row credit. CPU370 passes the exact nullable-metadata regression in
the actual image after12.21seconds. V371 preserves the same two bounded model
checks with only this one-line observer correction and fresh namespaces.
No installed/native arithmetic
source is modified and no full ADK run is admitted. The best short MFU screen
remains36.45%; sustained >50% and unchanged task accuracy remain unqualified.

Earlier dispatch status (2026-10-19,06:50UTC): V353 exits1 at06:40:21UTC
after363.23seconds. Its original scratch guard stops task work at15.87GiB
free after180.76seconds of the480second warmup; no measured interval exists.
All62completed/768interrupted attempts and the original hardware/source/log
evidence are preserved on disk. CPU361 exits0 after3.53seconds and
[independently audits](preparation/mtp4_M32_query5_mem200_state14_v353/failed_run_audit_v361.json)
all830attempts/1660snapshots,646original source pins,21hardware artifacts and
six actual q5 startup headers. Its673pins and328CPU queue/source/worker files
are separately retained. The success-only CPU354/355 audit remains unqueued;
no MFU, throughput, quality or sustained result is attributed to this attempt.
The [storage inspection](preparation/scratch_failure_v362/receipt.json) is
read-only and measures only the owned failed run:10.06GB remain, including
7.03GB in temporary sandbox files and1.89GB in compilation caches. It removes
nothing. The existing actor already shares immutable organizer archives/wheels
through read-only aliases; adding the same optimization again is unwarranted.

The [native fast-prefill investigation](preparation/fast_prefill_source_v357/README.md)
pins ten actual-image source files and confirms the generic EAGLE guard also
rejects MTP. Six exact-native helper/forward CPU fixtures pass344terminal-row
checks, with fixture decoder arithmetic. A private, unmounted configuration
overlay passes16native guard cases and17invalid-configuration cases; installed
and running sources are unchanged. This establishes no native model, numerical,
quality or performance qualification. An analytic work split also shows why
skipped prefix computations cannot be credited as executed useful work. No
full-serving retry or fast-prefill GPU experiment was admitted by those initial records.
The goal remains active and unachieved.

Earlier dispatch status (2026-10-19,06:25UTC): the guarded5090 five-query
candidate passes both full-model eager witnesses. The
[V351/V352 audit](preparation/mtp4_M32_query5_v349/closed_audit_v352.json)
independently verifies207responses per architecture, native/candidate/native
outputs and stops, actual5090 count64 selection, native4090 dispatch, all114
source pins per job and all emitted/cache/target-work totals. Jobs exit0 after
131.69/116.85seconds. CPU350's existing13.73second success is reused and retained;
six witness regressions pass. These are compatibility/accounting checks, not
task accuracy or ADK performance qualification.

The [V353 full-serving screen](preparation/mtp4_M32_query5_mem200_state14_v353/README.md)
is queued behind existing owners:480s warmup/120s measurement,26queue CPUs,
24CPU native quota,200GiB Docker/208GiB queue,1800s outer bound and exclusive
GPUs0–5. It preserves V331's exact initial14K adaptive state and serving policy,
adding only the witnessed guarded q5 extension and fresh namespaces; the failed
warmup-only CPU collector is omitted. All646source pins and actual frozen
configuration/Docker bindings pass before enqueue. Two preparation failures
and the abandoned partial preparation remain retained. Its independent CPU354/
per-GPU355 closure is prepared but must wait for the GPU353 terminal receipt.
The [first-principles review](preparation/first_principles_v356.json) derives
the37.17% useful-rate gap from the36.45% short reference and records why this
attention subset alone does not justify expecting50%. Full600s/all-ten-minute
and unchanged task accuracy remain unqualified; the goal is active.

Earlier dispatch status (queue readout2026-10-19,05:16UTC): performance work continues after
the user-authorized SSD firmware update, without physical voltage/cooling
checks as an admission prerequisite. The queue remains available to other
workloads; GPU6 is excluded.

The user requested fewer frequent checks. Unchanged successful regressions
will be reused, with admission and one final combined audit for the next run.
The [V319 current-configuration CUDA diagnostic](preparation/mtp4_M32_nsys_v319/README.md)
was queued at02:05:57UTC and ran02:06:25–02:20:14UTC, exiting0 after828.59s. It profiles
the current36.45% MTP4/M32 recipe before further small tile experiments.
Its CPU binding check passes;480warm/120observe and1800s total bounds remain.
The original ledger is valid, with a provisional28.1334–28.1506% worker MFU
and one measured context/task failure. This is not a new best. CPU320 exits1
after7.92s because its inherited selector reads Nsight launcher stdout rather
than serving stdout. V324 preserves both complete queues and the failure.
Corrected CPU326 binds the actual serving log with all six original M32
headers and passes at02:52:29UTC after19.15s. All gates are unchanged.
The [V328 native five-query split2 operations](preparation/query5_native_split2_v328/README.md)
close at02:53:26UTC after26.27/25.47s. Both pass all nine original BF16/FP64
cases and CPU329's independent rederivation, but add no material5090 gain over
the simpler tile and regress4090 at80/128contexts. No serving switch follows.
The [V331 host-capacity trial](preparation/mtp4_M32_mem200_state14_v331/README.md)
ran03:12:39–03:26:17UTC with579pins:200GiB Docker RAM, exact learned14K state,
26queue CPUs/native24CPU quota and two bounded owned CPU samples during warmup.
Native model arithmetic and the original actor/work/quality policy are preserved.
It exits0 after817.98s with an original valid480warm/120measure ledger:
audited33.1531–33.3465% useful MFU and two context/task failures. This
does not improve the previous36.45% short screen. Both warmup stack captures
exit1 with permission errors, retained for a bounded CPU-only output-group
fixture. CPU332 passes at03:32UTC after16.38s and verifies579pins, native MTP/M32,
hardware and per-GPU conservation. The new26-affinity/24-quota configuration
records1,146/1,194throttled CPU periods; sampled RAM reaches178.54GiB with zero
limit/OOM events. CPU335 reproduces and fixes the profiler output-group error,
and four collector regressions pass. Original failures remain retained.
The [Marlin native launch-family investigation](preparation/marlin_launch_v337/README.md)
targets the largest measured named-kernel cost without changing kernel bodies,
weights or precision. CPU338 compiles before a retained CPU-only driver-library
load error; corrected CPU340 passes at04:02:01UTC after4.88seconds, with all
eleven pins and outputs retained. Four focused CPU regressions pass for the
refined M48/two-CTA layout. The approved retry completes CPU342 at05:07:58UTC
after5.67seconds, including all20actual compiled row-partition checks.
Both49-pin GPU341 probes pass at05:13UTC after37.92/31.46seconds; CPU344
independently rederives every fixed numerical gate and timing median at05:15UTC
after10.87seconds. Both launch families are rejected: every M8192 graph case
is slower than native on both architectures. All terminal outcomes, compiled
inputs, source snapshots and CPU reports are retained. No new full ADK run or
serving switch follows from this branch.
The >50% sustained/accuracy target is unmet and has no reliable completion ETA.

The [post-firmware native/M32 comparison](preparation/after_firmware_audit_v184/README.md)
retains two480s-warmup/120s-measured ADK screens. Native V182 measures
21.2835–21.3862% useful MFU with zero task/context failures. M32 V183 measures
21.3835–21.4555% but has one measured context/task failure: #17 `requests_7205`
offers34199 prompt tokens and exceeds32K. M32 remains unpromoted. All2848
attempts across those runs are retained in5696 snapshots.

The [single-process executor screen](preparation/native_uni_after_firmware_v190/README.md)
closes cleanly at21.7611–21.8988% useful MFU,36519.08 uncached prefill tokens/s,
11859.91 sampled output tokens/s,4853.80 completed-call output tokens/s and
2256.78W. It has83 measured summaries and zero task/context failures. CPU
usage falls but RAM reaches188GiB with more reclaim/I/O pressure; varying
trajectories prevent a causal speedup claim. All309 pins/21 hardware artifacts
and1405 attempts/2810 snapshots verify. Both SSDs remain live; this is not a
durable hardware-fix claim.

[V188](runs_executor_native_sm89_v188/closed_audit.json) retains a4090 sampled
mp/uni output mismatch; all greedy cases and all5090 cases match. An independent
[native mp repeat](runs_executor_repeat_sm89_v189/closed_audit.json) changes the
same sampled answer and exactly matches uni, demonstrating native variability
on that input. The original failed witness is not relabeled a pass, and no
task-quality loss allowance is adopted. The [V193 loaded uni profile](preparation/native_uni_profile_v193/README.md)
closes with six raw traces,15.3727–15.4422% useful MFU and zero task/context
errors. Its V196/V197 CPU readouts verify the evidence and process-launch
correlations; substantial instrumentation and dynamic trajectories limit causal
interpretation. The [V205 CUDA/graph diagnostic](preparation/native_uni_nsys_v205/README.md)
closes at19.2053–19.2336% useful MFU with zero task/context errors. V214 corrects
historical graph records outside the5s capture; every current activity joins
its launch API. Pre-API gaps occupy32.8–39.2% of the5090 spans. Plain FULL mode
is rejected after a5090 greedy mismatch and unused V1 hook. V217 preserves uniform-decode graphs but still fails the same5090 cold
greedy output check. V223 additionally preserves native one-query/multi-query
attention paths and exercises actual V2 replay; all nine4090 cases pass, but
the5090 still differs at token58 in its cold128 response. Its other eight cases
match and native controls across V211/V217/V223 agree exactly. The
[V223 retained audit](preparation/mixed_full_native_v223/closed_audit.json) keeps
that rejection. V226 now also retains all35 original piecewise capture objects
and their native capture-before-FULL order, with full cold/cache dispatch
receipts. Its [closed witness](preparation/mixed_full_native_v226/closed_audit.json) passes
all nine5090 cases but fails4090 cold128 at index84. Cold dispatches use only
original eager large-prefill and uniform FULL decode paths; both architectures
now show changed native controls. Independent same-function native repeats
[V230](preparation/native_graph_repeat_v230/README.md) confirm native cold-output
variation on4090. [V236](preparation/mixed_full_inproc_v236/README.md) verifies
controlled in-process engines but still fails5090 cold128; the candidate stays
unpromoted and the V229 performance preparer remains unexecuted. The aligned
V235 short-trace audit measures18.31–18.95% useful MFU; its fixed-work scenario
without internal pre-API gaps gives25.83–26.64%, not an achievable bound.
[V232](preparation/global_decode_segments_v232/README.md) passes every fixed
FP64 gate but offers only small/inconsistent timing gains; native16 segments
stay unchanged. The pinned public E2B assistant passes the independent V244
payload/effective-token-ID audit, with the original V238 annotation-comparison
failure retained. [V242 native MTP compatibility](preparation/mtp_native_compat_v242/closed_audit.json)
passes on both architectures with actual V2/Gemma4 proposal and standard-verifier
calls, two BF16 drafts, original QAT/BF16 target and target KV/embedding sharing.
[V251 committed-position witnesses](preparation/mtp_committed_positions_v251/README.md)
both fail before inference on an adapter constructor keyword mismatch; all
source snapshots and partial outputs are retained. Corrected
[V255 witnesses](preparation/mtp_committed_positions_v255/README.md) pass on
both architectures after38 CPU regressions. Each reconciles276 emitted tokens,
12,344 uncached prompt tokens,12,615 useful target queries and all canonical
FLOPs against actual response IDs and cache hits. The native
[V253 MTP2 ADK screen](preparation/mtp_uni_w480_m120_v253/README.md) completes
with346 pins,480s warm-up and120s measured work under the original V190 policy.
Its independently audited readout is26.0645–26.2761% useful MFU,42,904.18 uncached prefill
tokens/s and14,603.22 sampled output tokens/s, with zero task/context errors.
The CPU closure verifies346 source pins,21 hardware artifacts, native MTP on
all six ranks, exact per-GPU work conservation and1376 attempts in2752 snapshots.
Mean six-board power is2353.98W; aggregate DRAM read/write is1753.51/386.98GB/s.
The [V261 loaded MTP CUDA diagnostic](preparation/mtp_uni_nsys_v261/README.md)
completed at19:11:31UTC after828.19s, adding the bounded5s capture to the tested
serving policy. Its independently audited useful MFU is24.7929–24.8816%, with zero measured
task/context failures. V267 verifies all382 source pins,21 hardware artifacts,
native MTP on all six ranks and1347 retained attempts. The actual5.00012s
capture and campaign clock agree within610ns. Marlin uses40.16–46.63% of summed
named-kernel time, supporting an operation-only Humming comparison; graph
internals remain separate. One retained warm-up context failure on #76 `fastapi_14605` backs the
adaptive trigger off16K to15K. The full campaign is not clean. Dynamic trajectories differ from V190; no causal
speedup or task-quality gain is claimed. A pinned
[FA4 consumer-source check](preparation/fa4_consumer_source_v264/README.md)
finds that its SM120 default path rejects paged KV and exceeds its documented
shared-memory budget at both Gemma head sizes; no backend is changed.
The [V269 W4A16 source check](preparation/w4a16_source_v269/README.md) verifies
all eight installed adapters/selectors still match V18. Reuse V39's slower
Triton and shape-dependent BF16-cache results. The profile now justifies
[V273's installed Humming operation screens](preparation/humming_projection_v273/README.md):
17 CPU regressions and two actual-argv fixture replays pass. Both44-pin
GPU0/2 jobs now close with exit1 after123.20/110.78s. Their initial saved
results keep every native Marlin case passing, while Humming exceeds the
unchanged FP64 outlier bound in5/4 cases. Passing large-row gains are modest
and some small-row timings regress. The V278/V282 CPU attempts preserve file-
permission failures on root-owned output/reference tensors. Read-only exports
match every original SHA, preserve original metadata, and pass actual UID1000
load/dtype checks on all three required files. The corrected60-pin V284 audit
closes successfully at21:05:24UTC after7.86s, independently verifying48 FP64
comparisons,24 candidate/native comparisons and every available timing median.
All24 native controls pass; Humming still fails five5090/four4090 cases.
V287 verifies60 source pins and64 copied CPU queue/source/worker files.
Both failed audit attempts, the rejected
V275 entrypoint recipe and initial preparation hash failure are preserved.
No Humming serving trial or threshold change follows.
The [four-draft native witnesses](preparation/mtp4_native_v279/README.md) now pass
on both architectures with46 source pins each. V280 independently rechecks
actual V2/MTP4/standard-verifier runtime, source/ledger bytes and all five
responses: each reconciles276 emitted tokens,12,344 uncached prompt tokens,
12,615 target queries and58,139,378,630,656 canonical useful FLOPs.84 accounting
and14 launcher CPU tests pass; original two-draft defaults remain guarded.
The [V281 unprofiled MTP4 screen](preparation/mtp4_uni_w480_m120_v281/README.md)
closes with422 source pins,480s warm-up and120s measurement, preserving
V253's original policy and initial16K state. Only native draft depth, its
matching observer and fresh namespace change. It started20:51:46UTC; all six
actual ledgers confirm MTP4/async and matching source hashes. Campaign clocks
record measurement at21:02:35–21:04:35UTC; exit0 follows at21:05:14 after807.81s.
Its original ledger is INVALID with1,408 measured request records, despite
zero task/context errors and160 summaries. The reported39.4355–39.5965% values
remain an unqualified diagnostic; V253 remains the verified short-screen best.
Initial inspection confines invalid records to rank3, with31 native cumulative
preemptions versus0 on the other ranks. V287 retains and verifies422 source
pins and222 queue/source/worker files. The separate25-pin V289 CPU diagnostic
closes at21:20:16UTC after10.84s, verifying422 original source pins,21 hardware
artifacts, all six native MTP counters and1,466 attempts/2,932 snapshots.
Rank3's measured KV usage peaks at99.8248% and preemptions rise25->31; the
other ranks remain at0. V295 verifies25 CPU source pins and31 copied files.
The original ledger remains invalid. V285/V286 success audits stay unqueued;
no MTP4 performance or accuracy qualification is claimed.
The [V291 MTP4 KV-capacity screen](preparation/mtp4_mem95_uni_w480_m120_v291/README.md)
completes with455 source pins. It changes only GPU-memory-utilization0.90->0.95
and fresh namespaces, preserving all arithmetic, precision, verification,
sampling, B128/P8192/setup8 and initial16K state. Retained memory peaks leave
over2GiB per card after the estimated extra allocation; that estimate does not
establish a candidate peak. Actual unchanged config/Docker binding functions,
assistant/witness hashes and port21091 bind/close pass on CPU. The bounded
480warm/120s screen started21:24:01UTC after existing owners and V289. All455
pins and six MTP4/async headers verify; the actual native command uses0.95.
Measurement ran21:34:51–21:36:51UTC; exit0 follows at21:37:34 after813.26s.
The original ledger is valid with zero invalid records and reports independently checked
33.2768–33.7299% useful MFU,57,834.53 uncached prefill and15,849.27 sampled
output tokens/s. However, a measured context/task failure on #69
`fastapi_14455` leaves this screen unqualified:32,124 prompt tokens plus the
original768-token reserve exceed32K. The unchanged policy learns15K from16K.
Its core V292/V293 reports verify455 source pins,21 hardware artifacts, all six
native MTP counters, exact per-GPU conservation and1,525 attempts/3,050 snapshots.
The CPU job exits1 after those outputs at a final wrapper lookup using the old
V281 prefix. V305 retains the failure and independently rechecks the completed
reports through the correct V291 indexes, preserving all27 CPU source pins and
33 copied files. The measured context failure remains; no new best promotion.
The [MTP4/M32 composition check](preparation/mtp4_M32_joint_v301/README.md)
passes its34-pin CPU302 import/forwarding fixture in13.71s, exposing only code and a
byte-identical local model config, no weights or GPU devices. Original CPU301's
outside-repository config-pin rejection and all15 source snapshots remain
retained. Static helper/proof checks do not establish joint runtime behavior;
the actual Docker/entry/constructor CPU replay passes with execution stubbed.
The first GPU303 recipes retain their before-admission runtime-source locality
rejection. Corrected V309 separates queue source pins from all eight unchanged
runtime input/assistant hashes. Both92-pin GPU0/2 witnesses start22:43:01UTC
and close with exit0 after110.31/92.48s. V310 independently verifies all sources,
native proposal/standard-verifier/sharing and selected M32 calls, all five
emitted-ID/stop pairs and all10 real response ledgers per architecture.
Each reconciles552 emitted tokens and116,278,757,261,312 canonical useful FLOPs.
The separate [V312 joint ADK screen](preparation/mtp4_M32_mem95_state15_v312/README.md)
starts22:50:39UTC with539 source pins. It retains V291's0.95 KV/native MTP4
policy, adds the witnessed M32 composition and copies the exact learned15K
adaptive state. Actual config/Docker binding and source checks pass on CPU.
It allows480warm/120measure,24CPU/188GiB Docker/208GiB queue and1800s exclusively
on GPUs0–5. GPU exit0 follows23:04:08UTC after808.42s; V313/V314 independently
confirm539 pins,21 hardware artifacts, six M32 headers/native MTP counters,
exact per-GPU conservation and1,521 attempts/3,042 snapshots. The valid120s
ledger measures36.4500–36.5148% useful MFU,64,133.64 uncached prefill and
17,229.53 sampled output tokens/s, with2,717.92W/326.150kJ and aggregate DRAM
read/write1,887.04/520.09GB/s. There are zero measured task/context errors and
234 summaries. One warm-up failure on #111 `rich_3472`,19.97s before measurement,
backs the unchanged adaptive trigger15K->14K; the full campaign is not clean.
No causal M32 speedup, task-quality or sustained qualification follows.
The [V315 five-query operation](preparation/query5_M32_v315/README.md) passes all
nine original-FP64/causal/finite cases with bit-identical samples on5090/4090.
It reuses the native2D kernel with M32/four warps only for global q5, leaving
prefill/local/q1..4 settings unchanged. V316 freshly rederives all numerical
and timing evidence on CPU. Graph timing ratios are1.11–1.47 on5090 but0.77–1.14
on4090; the80-context4090 regression rules out a blanket serving switch.
V317 retains all32 CPU source pins and38 queue/source/worker/report files.
The CPU-only [V265 lane-order candidate](preparation/interleaved_lanes_v265/README.md)
is exactly equivalent to retained V125 submission ordering on all768 lanes.
Reuse V125's negative short screen; no repeat GPU job is prepared or queued
without new profile evidence justifying a revisit.
Sustained600s/all-ten-minute >50% useful MFU and unchanged task accuracy remain
unqualified.

Historical recovery status as of10:27UTC on2026-10-18: the user-authorized
[hardware/vLLM controls and targeted firmware update](preparation/nvme_reproduction_v176/README.md)
updated only the failing `/alex` SSD from4B2QJXD7 to8B2QJXD7, after verifying
a selected12.0GB code/configuration backup. Those selected files also passed
post-update verification. Both SSDs remain live, `/alex` is read-write, and
post-load SMART reports no critical warnings or media errors. The root SSD
firmware is unchanged. GPU Fryer plus SSD reads reproduce3.040V/4.656V BMC
readings without vLLM, before and after the update. The original controller
disappearance has not been reproduced. The original ADK replay stopped near
the CPU thermal limit after about35s of task execution; it is not a completed
ten-minute qualification. The queue service is restored but remains paused,
with GPU power limits restored. Electrical root cause, a vLLM-specific cause,
and a durable fix remain unproven. Performance work remains blocked.

After the user's reboot-only restart at10:54UTC, firmware8B2 persists and
SMART counters remain unchanged. [V178](preparation/boot_error_audit_v178/README.md)
preserves a newly surfaced previous-boot BERT record for BMC/Ethernet/USB4
PCIe link-down events and one corrected memory error; its invalid timestamps
prevent attribution to runtime versus shutdown or to the NVMe outages.
[V177's CPU-only profile analysis](preparation/prefill_budget_v177/README.md)
verifies all six original V40 traces and finds the pending global-prefill
optimization covers at most9.1–26.1% of their summed kernel duration. Its
1.55–1.58x operation ratio gives only1.035–1.103x in an optimistic serial
kernel scenario, not an achieved MFU gain. No GPU work or serving change
follows while hardware qualification remains blocked.

Earlier failure status (2026-10-18): `/alex` failed again at07:17:18UTC despite the
current boot's disabled PCIe power management. The controller was disabled;
ext4 aborted its journal and remounted read-only. The
[third failure audit](preparation/storage_failure_v168/audit.json) retains the
kernel/service logs, empty live worker/container/GPU process snapshots and
explicit EIO gaps. V165 has no verified completed measurement; the queued
V167 mixed-query probes have no verified result. No restart, reset, remount,
service change or additional artifact deletion was performed. Original QAT
weights were not deleted, but reads currently fail. Storage recovery and hash
verification are prerequisites for further GPU work.

The guarded M32 prefill worker and matched native-model witness are implemented;
[23 CPU tests pass](preparation/prefill_native_integration_CPU_v169/regression.json).
V167 now qualifies the missing mixed-query GPU cases. Native-model execution now passes the narrow V181 witnesses;
task accuracy and MFU improvement remain unproven. The previous1.55–1.58x attention
operation gain remains provisional for serving. Work is active toward the
full goal, with sustained50% MFU and unchanged accuracy unproven.

Before this third failure, `/alex` recovered after another external host restart.
The [full checkpoint verification](preparation/model_recovery_verification_v119.json)
matches the original QAT weights, config and tokenizer hashes. No repair or
reboot was performed by this inference agent. The
[storage failure audit](preparation/storage_failure_v103/README.md) remains
historical evidence; V91's full600-second qualification is not established.
All1,440 completed/partial V91 attempts are now preserved through the retention
helper. V96 ran but failed its client/internal request ID reconciliation;
[the retained failure](runs_spec_positions_witness_v96/closed_audit.json)
identifies the native randomized suffix. The correction passes11 CPU checks,
and [native V110 revalidation passed](runs_spec_positions_witness_v110/closed_audit.json):
four calls,148 emitted tokens and12,192 uncached prompt tokens reconcile with
the useful-work ledger. This is accounting evidence, not performance or
accuracy qualification. V115 failed before measurement during a second NVMe
controller outage; its partial attempts, persisted raw bytes and
[failure audit](preparation/storage_failure_v117/audit.json) remain retained.
The new boot disables PCIe ASPM and port power management; a passing SMART
health read and one completed retry do not establish a durable hardware fix.

The human authorized generated artifacts only, keeping QAT weights. The
[committed cleanup plan](preparation/cleanup_verified_plan_v109.json) selects
24 private workspace/cache directories in12 completed zero-task-error runs,
after retaining their inference evidence. Failed/interrupted runs, numeric
inputs, controls, result bytes, pending sources/inputs and the compiler seed
remain protected. [Cleanup completed](runs_generated_cleanup_v111/closed_audit.json):
all24 selected directories were removed,9,700 direct temporary files were
preserved, and net available disk space increased426.57GiB. The first256MiB
cleanup worker hit a confirmed cgroup OOM after four targets; its failure is
retained, and the8GiB continuation completed the exact same scope. Source and cleanup recipes were
committed on a separate local branch without changing the shared checkout or
index. [The evidence checkpoint](preparation/evidence_checkpoint_v112.json)
preserves11,008 selected episode snapshots and the pinned maintained source
closure. Sustained50% MFU with preserved accuracy remains unproven.

The learned compaction threshold is16,000 after eight automatic1,000-token
backoffs from24,000. The combined ceiling remains32,768. The
[recovered state](preparation/compaction_recovered_state_v111.json) is a
historical snapshot; cumulative counters do not qualify an interrupted window.

## Recent short screens and command

[V120](preparation/spec_mmap_local2d_setup8_b128_w240_m120_v120/closed_audit.json)
closed successfully after240s warm-up and120s measured at batch128 per GPU.
All248 source pins, six mmap speculative-observer headers and six-board hardware/power
coverage passed. It completed37 measured summaries with zero task/context
errors; the learned threshold stayed16,000 under the32,768 ceiling.

| Measurement | Result |
| --- | ---: |
| Useful BF16-reference MFU, all observed steps | 19.6578–19.7399% |
| Uncached prefill, all observed steps | 33,476.27 tokens/s |
| Sampled output, including ongoing calls | 11,133.03 tokens/s |
| Output from calls completed within the interval | 5,312.51 tokens/s |
| Mean six-board power | 2,034.70 W |
| Board energy over120s | 244.16 kJ |
| Aggregate DRAM read/write | 1,180.62 /329.52 GB/s |

This is a provisional short screen using native GPU-ngram4 and its V1 model
runner fallback. Minute bounds are17.1375–17.1833% and22.1403–22.3344%.
Storage recovery and dynamic trajectories differ from non-speculative V101
(18.5282–18.5447%): prefill rose while completed-call output fell. This does
not isolate a speculative speedup, establish600-second performance, or
qualify unchanged task accuracy. The
[actual context audit](runs_spec_mmap_local2d_setup8_b128_w240_m120_v120/20261018T034444Z-ce585455/context_occupancy_audit.json)
finds1,935 completed calls contained in the measured interval: median combined
length7,143, maximum21,771, none at31K.32K is the ceiling, not full occupancy.
The actual submission command was:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/spec_mmap_local2d_setup8_b128_w240_m120_v120/job.json
```

V120's997 attempts are retained in1,994 snapshots at original/archive addresses.
The [host audit](runs_spec_mmap_local2d_setup8_b128_w240_m120_v120/20261018T034444Z-ce585455/host_and_acceptance_audit.json)
observes21.35 CPU cores and23.48% cgroup I/O some-pressure over its sampled
interval; these overlapping stalls cannot be subtracted from MFU. Mean running
requests per replica were47/71/99/98/51/40 despite128 lanes each.
[Setup admission](runs_spec_mmap_local2d_setup8_b128_w240_m120_v120/20261018T034444Z-ce585455/setup_admission_audit.json)
shows median waits54/57/97/142/208/231s by rank. V125 tests interleaved lane
submission across replicas, preserving every lane's task rotation, B128x6,
setup8 and model/serving settings;23 CPU campaign/readout regressions pass.
The [V125 screen](preparation/spec_mmap_interleaved_setup8_b128_w240_m120_v125/closed_audit.json)
closed at16.7635–16.8125% useful MFU,27,132.56 uncached prefill tokens/s,
9,998.33 sampled tokens/s and4,847.18 completed-call output tokens/s at1,920.59W
(230.47kJ/120s). All279 source pins, six headers and hardware coverage pass;
60 measured summaries finish with zero task/context failures. Setup wait
medians become120/117/121/113/115/123s, but mean running requests fall to
51/59/67/53/54/57. This balanced ramp does not improve total useful throughput.
The candidate is unpromoted and the original controller/test bytes are
[restored](preparation/interleaved_not_promoted_v125.json); no600s trial follows.
Dynamic trajectories differ, so the comparison does not isolate causality.
Its [context audit](runs_spec_mmap_interleaved_setup8_b128_w240_m120_v125/20261018T042758Z-f8d7dfdb/context_occupancy_audit.json)
finds1,650 contained completed calls, median combined7,682.5 and maximum32,512;
one reaches31K and none exceeds32,768. This one call does not establish uniform
full32K throughput. All994 attempts remain in1,988 retained snapshots.

Two operation candidates remain unpromoted. V123 relaxes the pinned native
split-KV host guard for global q2..5 and masks zero-mass segment maxima before
the unchanged reduction. Both architectures pass the original represented-input
FP64 budget, ragged causal boundaries and the negative-logit control. At128
physically disjoint31,422–31,485-token contexts, q5 improves about23% on5090 but
slows on4090. V124 groups eight queries per block with eight warps; numerics
pass but it is slower on both GPUs. Sources, samples and failures remain
retained under `runs_short_global_3d_v123/` and
`runs_grouped_short_global_3d_v124/`. Their controlled-retrieval capture is not
an ADK actor, and operation timings establish no whole-model quality or MFU.

The next bounded hypothesis is one native GPU-ngram draft instead of four.
V120's observed counters show662,956 draft steps,2,651,824 proposed tokens and
656,102 accepted draft tokens; native counters and post-stop useful work are
different quantities. Two target queries fit the original query block and
could reduce rejected verification work; this is not a speed forecast.
The ledger's committed-position arithmetic is unchanged and now explicitly
permits only one/four drafts, reporting the actual count.48 CPU scheduler,
witness and capture-launch checks pass, including one-draft rejection and two
optimistic callbacks. V129 stopped before inference because the packaging
wrapper ran again under multiprocessing spawn. Its failed source/logs are
retained. V130 adds a main guard, passes an actual child-import/no-side-effect
CPU check and [passes the native four-call accounting witness](runs_spec1_positions_witness_v130/closed_audit.json).
It reconciles148 emitted tokens,12,192 uncached prompt tokens and12,336 useful
target queries; this establishes accounting only.

[V132](preparation/spec1_mmap_local2d_setup8_b128_w240_m120_v132/closed_audit.json)
then screens one draft with the original rank-grouped B128x6 controller,
240s warm-up and120s measured. It closes at15.2228–15.2703% useful MFU,
25,908.16 uncached prefill tokens/s,8,745.48 sampled tokens/s and4,290.48
completed-call output tokens/s, using1,775.97W/213.12kJ. All six native
one-draft headers and hardware coverage pass.61 measured summaries complete
at16K with zero task/context failures. The candidate is slower and remains
unpromoted; no600s run follows. Dynamic trajectories prevent a causal
equal-work speedup claim. All1,001 attempts remain in2,002 retained snapshots.
Its actual contained calls reach at most20,502 combined tokens, so this is
also not uniform full32K performance.

The [graph-size audit](runs_spec_mmap_local2d_setup8_b128_w240_m120_v120/20261018T034444Z-ce585455/scheduled_graph_size_audit.json)
finds native capture capped at512 tokens. Some V120 decode-like steps on
GPUs2/3 exceed that scheduled size. These are scheduled-size observations,
not physical graph-dispatch or rejected-work timings. One draft fits that
cap but still lowers observed throughput.

Further bounded screens preserve the original quality budget:

- [V135](runs_atomic_down_GPU_v135/closed_audit.json): optional native Marlin
  atomics pass all six represented-input cases on5090, with identical sampled
  outputs but no consistent timing gain. Native BF16 dispatch disables this
  option on4090. No serving change is promoted.
- [V138](runs_attention_geometry_v138/worker/result/completion.json): an oracle
  top128 renormalized approximation and centered first-order attention fail
  the original FP64 budget on the controlled31K capture. These are not full
  SparQ or TaylorShift implementations. No GPU implementation follows.
- [V139](runs_kv_precision_CPU_v139/worker/result/completion.json): all six
  FP8-E4M3 K-only/V-only/KV, unit/past-prefix-amax cases fail that same budget,
  even with ideal FP64 attention after dequantization. BF16 cache remains.
- [V141](runs_kv_lossless_CPU_v141/worker/result/completion.json): exact BF16
  block packing passes all65,536 bit patterns, signed-zero/nonfinite controls,
  and all32,240,640 original K/V values. Prospective KV load bytes fall24.01%,
  assuming masked coalesced loads. Native allocation strides remain, plus
  metadata: this saves no allocated VRAM.

[V143's exact GPU load/checksum proxy](runs_kv_lossless_load_sm120_v143/closed_audit.json)
passes all BF16 patterns and every original KV bit on5090 and4090. Median
native/packed ratios are1.286–1.297 and1.309–1.315 across K/V, eager/graph and
warm/evicted cases. These isolated reads justify an attention screen only.
[V145](runs_kv_lossless_attention_sm120_v145/closed_audit.json) then replaces
only the two pinned native K/V loads and metadata wiring; the complete
original arithmetic/control AST is recoverable. Its first near32K q1 case
fails the declared native-output bit-equality gate on both architectures,
although both outputs pass the unchanged FP64 budget. Of524,288 BF16 outputs,
484 differ on5090 and542 on4090. Cold graph attention takes30.40 versus4.97ms
on5090 and34.89 versus8.82ms on4090. Compiled candidate resources reach255
registers/thread and920/648 bytes of stack versus184/178 registers and zero
stack in controls; these resource declarations are not spill-traffic counters.
The screen stops before q2/3/5 and boundary controls. No GPU writer, serving
integration or model-quality/performance promotion follows this slower result.

[V149](runs_spec4_graph640_mmap_local2d_setup8_b128_w240_m120_v149/20261018T061046Z-6ac5260e/closure_verification.json)
preserves the57 native control graph sizes and adds520/560/600/640. Native
CLI validation passes inV153 after retained CPU packaging failuresV148/V152;
the actual server log confirms all61 sizes and the640-token ceiling. The
120-second screen closes at16.2469–16.3027% useful MFU,25,948.33 all-step
uncached prefill tokens/s,10,425.09 sampled tokens/s and4,402.29 completed-call
output tokens/s. Six boards use1,912.54W/229.51kJ; DRAM read/write aggregate
1,104.60/339.90GB/s. All287 source pins, six headers and hardware coverage
pass.44 measured summaries complete at16K with zero task/context failures.
This slower candidate stays unpromoted. All975 attempts are retained in1,950
snapshots; contained calls reach25,042 combined tokens, with none at31K.
The wide provider-only MFU bound is not achieved utilization; the quoted
16.25% result uses the tight committed-position step ledger.

[V156's original-record audit](runs_initial_actor_load_CPU_v156/worker/completion.json)
finds only485 of768 V120 lanes had offered their first inference at the
240-second warm-up boundary:128/127/121/84/21/4 by rank. First submission is
not continuous readiness, and missing submissions do not identify the cause.
[V161](runs_initial_load_control_launch_failure_v161/closed_audit.json)
stops before inference because the launcher only admitted warm-ups through240s.
The controller now also admits480 explicitly;29 CPU campaign/readout tests
pass, including admission and measurement-boundary/cleanup cases. The corrected
[V165 control](preparation/native_mmap_local2d_setup8_b128_w480_m120_v165/admission_decision.json)
preserves non-speculative V101 inference settings with480s warm-up and120s
measured; this is a measurement-protocol control, not a claimed speedup.

V154/V157 preserve failed larger-prefill-tile attempts: M64/8warps requires
135,424 shared bytes with three stages and131,072 with one, exceeding the
101,376-byte hardware limit on both cards. No numerical/timing case completes
because the bundled capture fails. The known feasible M32/4warps/native-stage
kernel uses100,608 bytes. V159 isolates it behind the same FP64/causal/page
gates; the rejected M64 implementation is removed from maintained candidate
code, with its complete sources, partial inputs and compiler resources retained.
Both [5090](runs_prefill_query_reuse_sm120_v159/closed_audit.json) and
[4090](runs_prefill_query_reuse_sm89_v159/closed_audit.json) V159 screens pass
all four declared cases in25.71/27.90 seconds. All sampled native/candidate
outputs are bit-identical and pass the original FP64 budget. Median
native/candidate ratios across both real8192-query shapes, eager/graph and
warm/evicted cases are1.5799–1.5844 on5090 and1.5505–1.5542 on4090. These are
operation gains only. Mixed query groups, native model/server integration and
task accuracy still need qualification; the maintained serving policy is
unchanged. The corrected longer-warm-up V165 control is submitted separately.

The [research receipt](preparation/inference_research_v142.md) records the
primary-source constraints and why these screens do not qualify task accuracy.

The fixed-batch run `20261017T123348Z-2e715187` completed a 600-second
measurement on GPUs 0–5 using the competition-permitted
`gemma-4-e2b-it-qat-w4a16-ct` checkpoint. It used six independent vLLM 0.30.0
replicas, TP1/PP1/DP6, BF16 activations, the official ADK `mini-swe` profile,
and a maximum of 12 requests per replica. No batch sweep ran. Both client
records and sampled server counters reached 12 requests on every replica.
Tool execution, setup, grading and serving waits are included; model startup
and shutdown are excluded.

| Measurement | Result |
| --- | ---: |
| Completed model calls | 2,195 |
| Completed generated tokens, including reasoning | 1,469,415 |
| Generated tokens per wall second | 2,449.025 |
| Useful BF16-reference MFU | 4.5137–4.6201% |
| Useful BF16-reference MFU during provider intervals | 4.6889–4.7995% |
| Mean power, six GPU boards | 1,493.97 W |
| Integrated board energy | 896.38 kJ / 0.2490 kWh |
| Largest completed request, prompt plus output | 32,512 tokens |
| Largest completed summary, prompt plus output | 31,173 tokens |
| Successful summaries at learned 22,000 threshold | 51 |
| Observed scheduler preemptions | 0 |

MFU counts useful dense-equivalent matrix work against the six-board BF16
peak of 1,124.1 TFLOP/s. It excludes cached and padded work, and is not an
INT4 hardware utilization percentage. The range bounds unfinished requests
at the measurement boundary. Board power excludes the host. All six boards
have complete power and DRAM/PCIe observation coverage.

The run remains **provisional**: the context guard rejected inputs at the
initial 24,000 and then 23,000 compaction thresholds, automatically lowering
the persisted threshold to 22,000. There were 71 successful summaries overall,
including 51 started at 22,000; all completed naturally within 32,768 tokens.
The archived failed attempt for canonical task #20 (`rich_3777`) retried
from its original input. Its error remains in the summary, so the original
`valid_600second_window` flag remains false. This is an adaptation result,
not a clean sustained baseline or model-quality qualification.

The persistent state is
`/alex/gemma_swe_artifacts/adk_context_monitor/gemma-4-e2b-it-qat-w4a16-ct/32768/state.json`.
Later adaptive runs reuse the learned 22,000 threshold and retain the 1,000-token
backoff and 32K combined input/output ceiling. Later tool histories can still
require further reductions.

The layout uses independent replicas: model tensors and KV caches do not move
between GPUs. GPU peer-to-peer transfers are not used by this inference layout.
PCIe activity includes ordinary host/device traffic.

## Command and evidence

The actual run was submitted from the repository root with:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/fixed_batch12_v4/job.json
```

The queue ran `benchmarks/training_perf/inference_adk_qat_run.py` with
`--spec benchmarks/inference_records/performance/e2b_qat_20261017/preparation/fixed_batch12_v4/run_spec.json`
and a queue-owned `--output` directory. The specification binds checkpoint
hashes, prepared sources and the serving image. It requests 24 CPU threads,
a 160 GiB container, a 180 GiB queue budget and a 2,400-second outer timeout.
Actual job time including startup/cleanup was 791 seconds. The queue released
the six-GPU lease.

The closed record is
[runs_fixed_batch12_v4/20261017T123348Z-2e715187](runs_fixed_batch12_v4/20261017T123348Z-2e715187/).
`measurement.json` preserves original measurements and validity;
`readout_audit.json` recounts provider records, checks every completed
request/summary against the context ceiling, verifies observed per-replica
concurrency and recomputes throughput/MFU. It verifies sizes and SHA256 hashes
of all 14 hardware artifacts against the original manifest. Six of 567
server-metrics polls lack a metrics payload; hardware DRAM/PCIe and board-power
coverage are separate and complete.

Episode trajectories, model calls, compaction records, patches and grading
remain retained through `benchmarks/retain_inference.py`, including failed
attempts. Large hardware captures and runtime workspaces stay on `/alex`.
Earlier startup failures and the interrupted calibration run remain intact.

## Optimization toward sustained MFU above 50%

The current user objective is above50% useful MFU without quality loss. The
earlier10% target is an intermediate milestone; reaching it does not complete
the current objective. No QAT configuration is quality-qualified yet.

The finite baseline drains its task queue: three engines have effectively no
inference during the tail. Its useful prefill rate is 7,004 tokens/s and prefill
represents 69% of matrix FLOPs. Request residence-time counters separately show
252.9 summed prefill seconds and 9,459.8 summed decode seconds. These overlapping
request times are not GPU kernel timings. The profiles are retained as
`bottleneck_profile.json` and `execution_counters.json` beside the baseline.

The continuous cohort restarts original ADK tasks in fresh workspaces as lanes
finish, archiving every attempt first. It preserves canonical IDs, task affinity,
QAT weights, generation/tool policy and the 32K cap. It measures supplied load;
it is separate from the finite 129-task score. Different generated trajectories
also prevent treating these timings as an equal-work kernel speedup.

| 120-second continuous diagnostic | MFU lower bound | Generated tokens/s | Uncached prefill tokens/s | Board watts | Aggregate DRAM read GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch12 / prefill2048 | 7.24% | 4,001 | 12,495 | 1,575 | 1,806 |
| Batch24 / prefill8192 | 7.68% | 3,945 | 13,702 | 1,417 | 1,377 |

Both close without task/context errors, with four completed summaries each and
the learned threshold still 22,000. Neither establishes the target. Unfinished
requests leave wide MFU upper bounds of 13.14% and 16.56%; these are not achieved
utilization claims. [continuous_comparison.json](continuous_comparison.json)
and its CSV retain the source-verified comparison.

The next profile restores prefill2048 at batch24, separating concurrency from
the larger-prefill change. `inference_adk_qat_scheduler.py` forwards the native
async scheduler while recording actual logical query positions and sampled
heads. It excludes padding, prefix hits, discarded cancelled work and invalid
or preempted work. CPU timestamps enclose complete GPU steps, allowing tight
minute boundaries instead of assigning all work to response completion.
The host verifies all six source/checkpoint/architecture headers. A bounded
25-iteration Torch trace starts after45 seconds; profiler overhead is part of
this diagnostic, which cannot qualify a final sustained performance claim.

The first profile failed before readiness when the observer used normalized
HF serialization, which lacked `global_head_dim`. Its full native/server logs,
launch pins and CPU reproduction remain in
[failures/profile_v7_startup](failures/profile_v7_startup/).
The corrected `preparation/profile_b24_p2048_120_v8` binds the original checkpoint
config bytes and handles empty sampled-token lists during partial prefills.
Eleven CPU regressions pass. A separate CPU-only probe in the actual image
checks the real checkpoint ledger and source hash with the native base
constructor mocked; this is configuration evidence, not a GPU execution test.
Consult the queue's terminal receipt for its actual runtime outcome.

The unprofiled batch32 run used192 independent ADK sessions, a120-second warm-up
and600-second measurement. Actual logical GPU-step work bounds MFU tightly at
**11.0439–11.0450%**, with individual minutes from7.18% to17.25%. It delivered
16,965.7 uncached prefill tokens/s,6,304.9 sampled tokens/s including unfinished
calls, and5,363.8 completed-call generation tokens/s. Six boards averaged
1,944.7W and1,166.8kJ; aggregate DRAM read/write were2,262.3/185.2GB/s.
The [per-GPU bandwidth/power CSV](runs_b32_p2048_w120_m600_v9/20261017T162417Z-69956941/per_gpu_bandwidth_power.csv)
also retains same-window absolute PCIe rates in NVML's reportedKB/s units.

This is a **failed diagnostic**, not a qualified result. Five actor-input
context guards caused four recorded task errors and lowered the persistent
threshold from22,000 to17,000;159 summaries completed naturally within32K in
the measured window. The controller then raised during deadline cleanup.
[Recovered measurements](runs_b32_p2048_w120_m600_v9/20261017T162417Z-69956941/recovered_diagnostic_measurement.json)
retain the failure. The separate derived window uses the original start,
pinned12-minute budget, exhausted summary and later cleanup clock; it never
overwrites the incomplete original window or changes the queue exit code1.
Raw hardware coverage passes, but overall validity remains false.

Two same-container CPU snapshots show23.45 cores consumed on average and
85.75% of quota periods throttled. Docker exposed48 CPUs under a24-core quota;
future runs bind it to the queue-assigned CPUs. A
[matched CPU-only preload probe](preparation/preload_probe_v1.json) reduces
eight initialized ADK registries from1,751,466KiB total PSS to259,601KiB,
including the shared parent. That is an85.2% reduction in this fixture; actual
task memory and GPU throughput still require measurement. The parent has one
OS thread and never imports Torch. Two child processes each pass six actual
ADK evaluator/tool/compaction integration cases, with unchanged parent client
methods. Separate host tests cover task isolation, expired deadlines and
partial evidence retention. The successful V14 diagnostic below measures this
launch change together with higher concurrency and the resource fixes.

The fresh QAT serial quality reference closed successfully as
`adk-e2b-qat-full-serial-quality-reference-20261017-v10`. It generates and grades
all1,319 GSM8K,164 HumanEval and18 retrieval examples, with one active request
per replica. All1,501 original input prompts regenerate identically using the
actual QAT tokenizer/template; only input IDs are reused. Earlier BF16 output
and grade evidence cannot qualify this QAT model. Functional generation keeps
greedy seed42, original512/1024/128 natural-stop limits, a32K combined cap and
the same physical GPU per example. Answers/tests stay in the CPU grader.
This gate is separate from ADK task accuracy and sustained performance.
The [independent closed audit](preparation/quality_reference_v10/closed_audit.json)
verifies all1,501 cases,53 source pins, unchanged requests/usage,32K limits and
nonoverlapping requests on each physical replica. Scores are1,088/1,319 math,
115/164 code and18/18 retrieval, with1,362 natural stops and139 original-cap
length stops. This provides the1,501 paired outcomes for future accuracy
comparisons. The original per-case preservation criterion is superseded by
the statistical assessment described below. Generation/grading took1,468.9seconds; whole job
including startup/cleanup was1,593.8seconds. Future quality dispatch interleaves
the replica-grouped input file while preserving exact within-replica order;
four CPU regressions pass. No reference generation is repeated.

The first batch128 diagnostic, V12, failed during task setup when per-task
snapshot/wheel copies filled the scratch disk. Its partial data and
[resource failure](runs_fork_b128_p8192_w120_m120_v12/20261017T172853Z-b2bc7397/resource_failure.json)
remain retained. The original queue receipt is empty after ENOSPC; its exact
exit code/completion time are unknown. No performance or quality claim comes
from this run. At the last useful host sample, anonymous memory was43.4GiB
and file cache110.8GiB, with no OOM kills. CPU affinity reduced throttling to
2/2,213 quota periods and725microseconds total, compared with85.75% previously.

After the owned container/worker stopped,112,142 verified identical immutable
input copies were hardlinked within the stopped run, recovering97,601,400,832
allocated bytes. Every path/content hash and original metadata is retained in
the [byte-exact compressed journal](preparation/fork_b128_p8192_w120_m120_v12/deduplication_manifest.json).
Unique failures, editable workspaces, models and original datasets are untouched.
The temporary admission pause was released after disk headroom returned.

The V14 diagnostic used128 sessions per GPU, prefill budget8,192,
**240-second warm-up and120-second observation**. The parent now reuses
only snapshot archives and wheels from their read-only input mount. The native
SDK destination guards and editable workspaces remain private.21 actual-SDK
checks pass, plus a native `extract_snapshot` test that verifies immutable
archive reads/removal, private edits, original path-traversal rejection and
retained outputs.17 host process/deadline/resource checks and the input
deduplication preservation case pass. The actual prepared parent probe confirms
one OS thread and no Torch import.

The launcher requires64GiB free before creating task workspaces. A local
two-second observer stops only the owned CPU parent at16GiB free, terminates
task refill and records a resource failure. It does not report a user
cancellation. V14 closed successfully with exit0 in537.3 whole-job seconds.
Its120-second observation measured **17.4992–17.6305% useful MFU**, with
minute lower bounds21.13% and13.87%. Actual step counters record24,991.6
uncached prefill tokens/s and12,450.5 sampled tokens/s, including unfinished
calls. Completed calls alone account for4,696.8 generated tokens/s; these are
different accounting scopes, not interchangeable speed estimates.

Six boards averaged2,394.7W and287.36kJ over that same interval; aggregate
DRAM read/write were3,437.5/298.3GB/s. The
[per-GPU CSV](preparation/fork_b128_p8192_w240_m120_v14/per_gpu_bandwidth_power.csv)
also preserves PCIe rates in NVML's nativeKB/s units. All74 archived source pins,
21 hardware artifacts and all six step headers pass the
[closed audit](preparation/fork_b128_p8192_w240_m120_v14/closed_audit.json).
There are no task/context errors, and19 summaries complete naturally inside32K
at the learned17,000 trigger. This is a successful short diagnostic; sustained
600-second MFU and full matched candidate quality remain unqualified. The
actual fixed configuration was submitted with:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/fork_b128_p8192_w240_m120_v14/job.json
```

V13 was withdrawn before launch to include a compaction concurrency fix without
a redundant GPU run. A peer could lower the global threshold after another
episode configured its attempt, causing a second backoff and incorrectly
labeling a summary with the newer threshold. Three actual-SDK regressions
reproduce these cases; the candidate preserves the applied threshold, and all
30 monitor/runtime regressions pass. V14 uses those verified prepared bytes
and the original learned state. Its queue position replaces V13's; other
running workers and their pinned sources remain unchanged.

The V14 native log confirms one API process handled all six engines.35 of43
measured metrics requests time out. The eight successful samples show23–55
running requests per engine, no waiting/preemptions and under35% KV occupancy;
the sparse gauges do not prove continuous occupancy. CPU samples average21.82
cores with zero measured throttling. The deprecated module entrypoint calls
single-worker `run_server` directly; vLLM0.30's CLI dispatch is required to
activate multiple API processes. The exact installed source is retained in the
[CPU dispatch proof](preparation/fork_api6_b128_p8192_w240_m120_v15/native_cli_dispatch_CPU.json).

V15 compares the sameB128/P8192/240warm+120second configuration using six
native API workers. It preserves checkpoint, BF16 arithmetic/KV, sampling,
tools and sticky physical-replica routing.31 actual ADK/runtime/compaction
checks pass, including preservation of every server flag and routing header.
The actual native CLI parser dispatches six API workers in a CPU-only check;
only the unavailable device-type default is mocked, and no engine/CUDA context
is constructed. The initial no-device parser failure is retained. This is
configuration evidence; GPU performance and quality remain pending.

V15 failed before Docker/model launch because its original2,657-file compiler
seed had disappeared. The exit1/19.40second receipt,82 source snapshots and all
14 worker artifacts are preserved under
[the startup failure](failures/api6_v15_missing_compiler_cache/).
A CPU-only read of V14's retained private cache recovered2,656 byte-identical
original payloads totaling1,109,299,190bytes, with original mtimes. Only the
changed CUDA driver cache index is omitted for native regeneration. V17 retried
the same API6 configuration with this verified private seed; no inference
outcome comes from V15. Its actual command was:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/fork_api6_b128_p8192_w240_m120_v17/job.json
```

V17 observes **23.2303–23.3768% useful MFU** in its120-second measured window,
with minute lower bounds22.70% and23.51%. Actual step counters record46,475.3
uncached prefill tokens/s and8,253.2 sampled tokens/s; completed calls alone
account for3,148.8 generated tokens/s. Six boards average2,094.75W and251.37kJ;
aggregate DRAM read/write are1,494.20/317.61GB/s. Six actual API workers and the
native replica-header routing are observed. This supplied-load cohort changes
its prefill/decode mix, so these observations are not a fixed-input kernel
speedup.29 summaries complete naturally at17K with zero context failures.

The controller then fails deadline cleanup, so **V17 remains a failed
diagnostic**. All169 source pins and21 hardware artifacts verify in the
[failed audit](preparation/fork_api6_b128_p8192_w240_m120_v17/failed_diagnostic_audit.json).
Its original summary records1,001 attempts;69 additional interrupted partial
episodes omitted from progress remain retained separately. Original receipts,
summary and measurements are unchanged. The last successfully closed short
diagnostic remains V14, and neither run qualifies sustained50% or model quality.

The cleanup protocol reused a relative socket timeout independently for
connection/send/read, while RPC and host both had12seconds grace. Two CPU
regressions reproduce these deadline faults. RPC now spends one total budget,
with16seconds reply grace below the host's20seconds wait. Unexpected cleanup
exit codes still fail the campaign; partial evidence and deadline exclusions
remain intact.56 relevant CPU/process/retention regressions pass. These are
controller changes, with original GPU arithmetic unchanged.

The full API6/B128 quality comparison V16 closes with exit0 in213.18seconds,
including56.30seconds for generation/grading of all1,501 original QAT inputs.
Scores are1,087/1,319 math,118/164 code and18/18 retrieval, compared with
1,088/115/18 in V10. The aggregate improves from1,221 to1,223, but29 previously
correct cases become incorrect and31 become correct.875 token streams are
identical. The legacy receipt **fails its per-case preservation rule**; that
rule is superseded by the user's clarification and V36 below. No candidate
is promoted. All94 archived source pins, frozen inputs, physical ranks, caps,
usage and complete coverage verify in the
[closed audit](preparation/quality_api6_b128_v16/closed_audit.json).
The [paired diagnostic](preparation/quality_api6_b128_v16/paired_diagnostic.json)
retains finish reasons and first token divergences. Every lost case has a
changed token stream; this does not identify a particular kernel as its cause.
Reference generation and grading are not repeated. Individual answer swaps
alone do not establish accuracy degradation.

The next loaded-path profile is prepared as
`preparation/fork_api6_b128_p8192_profile100_w240_m120_v21/job.json`.
It keeps API6/B128/P8192/240warm+120seconds and combines the necessary cleanup
retry with a bounded100-iteration Torch trace during the measured interval.
Profiler overhead is included; this diagnostic cannot qualify sustainedMFU or
model quality. Its purpose is to identify the
loaded-path bottleneck before any backend change.
It was enqueued after V16's failed gate was assessed, explicitly retaining
diagnostic status. The source-pinned V21 worker starts at19:59:22UTC; original
quality outputs and the per-case gate remain unchanged.

V21 now closes successfully with exit0 in539.56whole-job seconds. Its profiled
120-second interval records **19.1510–19.2584% useful MFU**, minute lower bounds
17.58% and20.62%,37,362.9 uncached prefill tokens/s and7,506.1 sampled tokens/s.
Completed calls alone yield2,919.6 generated tokens/s. Six boards average
1,762.03W/211.44kJ; DRAM read/write are1,298.66/287.38GB/s.26 summaries stop
naturally at17K, with zero context/task errors and successful deadline cleanup.
All61 archived source pins and33 hardware artifacts verify in the
[closed profile audit](preparation/fork_api6_b128_p8192_profile100_w240_m120_v21/closed_audit.json).
89/89 measured server polls succeed; observed CPU throttling is zero. Peak
observed cgroup memory reaches160.00GiB under its160GiB cap. Profiling and the
changing request mix prevent treating the difference from V17 as a kernel
speed comparison. This remains a120-second diagnostic without established
quality non-inferiority, and does not qualify sustainedMFU.

The six100-iteration traces attribute38.84–46.20% of raw kernel duration to
Marlin and43.78–50.17% to attention; dense GEMM accounts for1.09–2.48%.
The [kernel readout](preparation/fork_api6_b128_p8192_profile100_w240_m120_v21/kernel_breakdown.json)
retains original trace hashes and available matrix-shape correlations. Only
10–28% of Marlin kernels have matching CPU shape IDs; CUDA graph replays limit
that attribution. GPU0/1/5 have27.7–44.1% kernel-interval coverage within their
short profiler spans, versus57.8–71.8% on GPUs2/3/4. These profiler-affected
fractions do not prove whole-job idle time or its cause. Both attention and
projection work require investigation before another batch increase.

CPU-only native provider checks also cover15 original individual/fused matrix
shapes on mocked SM89/SM120 targets. Triton W4A16 and installed Humming0.1.12
accept the original group32/BF16 schema. This is eligibility, not real execution,
numerical accuracy or speed. The first two CPU fixtures omitted a device
capability query, causing a false Marlin rejection; the earlier registry
explanation was incorrect. The corrected
[v3 fixture](preparation/linear_backend_feasibility_v18_v3.json) accepts Marlin
on all30 shape/architecture combinations. V14 already proves real native Marlin
execution. Machete
requires Hopper, Conch rejects group32, and Exllama requires FP16 activations.
No backend change is enabled. The
[prospective numerical plan](preparation/linear_backend_numerical_plan_v18.json)
fixes represented-input FP64 accuracy limits and bounded operation costs before
any such GPU evaluation, conditional on the next measured bottleneck.

The represented-weight FP64 helper passes six CPU regressions in the actual
native Torch2.13 image. A read-only audit of12 original matrix shapes covers
90,832,896 weight values: BF16-rounding RMS error is0.138–0.144%, with21.7–25.8%
of values changed. These are weight-representation differences, not native
kernel output error or model-accuracy loss. The
[weight audit](preparation/weight_rounding_audit_v19_v2.json) retains selected
tensor hashes and original config/header hashes. Initial fixture/large-quantile
failures remain preserved. Exact linear percentiles now also handle the original
wide MLP matrices, which exceed Torch's2**24-element quantile limit. No production
arithmetic or GPU backend changes have been enabled.

The native Triton provider's CPU weight-preparation path now passes an exact
[layout audit](preparation/triton_layout_audit_v20.json):16 original/fused cases
cover159,252,480 integer/scale products, including local/global QKV and narrow/
wide MLP gate-up. Its repacked N axis reconstructs every original group32 value
exactly. Only CUDA classification and TP1 metadata are mocked; actual provider
preparation runs on original checkpoint tensors. No GPU kernel, model output,
performance or model-quality qualification comes from this CPU proof.

An independent
[checkpoint shape audit](preparation/checkpoint_matrix_shape_audit.json)
reads only tensor metadata and16-byte original shape tensors. Its1,876,819,968
quantized projection parameters give exactly3,753,639,936 FLOPs per useful
query, matching the architecture-derived ledger. The BF16 vocabulary head is
counted separately per sampled token. This checks accounting, not performance
or numerical model accuracy.

The real-input capture helper passes five CPU cases in the original native
Torch2.13 image. Hooks require all six local/global QKV and narrow/wide MLP
projections, ignore initialization/wrong row counts, require actualBF16 and
retain private8192-row copies. The selected original natural long-context
input excludes grader fields. Capture has not executed on a GPU; this is
preparation for represented-input FP64 checks, not numerical qualification.
The single-GPU immutable-image runner passes seven CPU lease/source/resource
guards. Original V22's420-second capture proposal was prepared pending
loaded-path attribution and was never enqueued. The initial preparation
allowlist rejection is retained; no GPU attempt comes from that rejection.

After V21, V25 extends the same capture to original local/global attention
Q/K/V, native outputs and scale/window/softcap metadata. Eight native Torch CPU
cases pass. Its one fresh natural context has prefix caching disabled, so the
first8192-token chunk has no earlier request history. This avoids another model
startup solely for attention inputs. The420-second physicalGPU0 capture is
queued; original V22 was never enqueued and remains preserved as superseded.
Its original command:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/actual_projection_attention_capture_v25/job.json
```

V25 stops before generation because native MsgpackEncoder rejects the Python
callback passed through `LLM.apply_model`. Its81.94second exit1, all15 original
source pins, logs and selected input are retained under
[the capture failure](failures/input_capture_v25_serialization/). No generated
token or numerical result comes from this attempt. V27 uses native named worker
extension methods and string/path-only `collective_rpc` messages. It preserves
the serialization policy. Nine actual native CPU hook/extension tests, both
native codec messages and seven runner guards pass before the bounded retry.

V27 closes with exit0 in85.09seconds. One unchanged natural input has31,485
prompt tokens and one generated token, inside32K. The native model supplies
all14 actualBF16 tensors: six projection inputs plus local/global Q/K/V and
attention outputs from the first8192-token chunk. The independent
[closed capture audit](preparation/actual_projection_attention_capture_v27/closed_audit.json)
verifies all18 source snapshots and every tensor's stored bytes, shape and
hash. The629,147,048-byte safetensors file remains on the artifact disk with
its original permissions; metadata/input/model-call/source evidence is retained
in `runs_actual_capture_v27/20261017T202610Z`. This is operation-input evidence,
not full model quality or performance qualification.

The CPU FP64 attention oracle passes three scalar/GQA/mask/scale/softcap tests.
It compares64 evenly spaced queries, every output column and all8192 original
K/V positions. Native local/global RMS error is0.16854%/0.16190%. The original
raw maximum/RMS gate **fails** on global attention:6.71583% exceeds6.25%.
That failure remains retained. The
[representation-floor investigation](preparation/attention_BF16_floor_v30.json)
proves that no BF16 output can satisfy that bound at these inputs: at
row4680,column404, FP64−8.658176535102704 rounds to−8.6875, exactly the native
value. Even ideal nearest-BF16 has the same6.71583% normalized maximum error.

Before any GPU candidate, the
[corrected computation budget](preparation/attention_operation_corrected_budget_plan_v31.json)
keeps rawRMS<=2BF16 unit-roundoffs and candidate/nativeRMS<=4unit-roundoffs.
The maximum bound applies to error beyond the pointwise nearest-BF16 absolute
rounding floor, at the same16unit-roundoffs times referenceRMS. Raw errors are
still reported. Three CPU tests prove the unavoidable rounding case, reject a
computation outlier despite small aggregate RMS, and refuse changed output
precision. Native maximum excess is1.3894%/1.7895%, under6.25%; both controls
pass this corrected test. The original failing audit and exact FP64 oracle
bytes remain unchanged. This corrects an impossible output-format test; no
model arithmetic, reference generation or full paired-quality criterion changes.

The installed FlashInfer0.6.18.post1 native validator accepts head256/local512
and head512/global BF16 text configurations on suppliedSM89/SM120 metadata.
The actual Gemma verifier forces Triton when FA4 is unavailable and the backend
is unspecified, while preserving explicitFLASHINFER. The
[CPU eligibility proof](preparation/attention_backend_eligibility_v29_v2.json)
also shows the native Triton/FlashInfer composite is SM100-only in this image;
the broader documentation's Blackwell wording does not establishRTX5090 support
for that composite. The original CPU import-path failure is retained. None of
these checks executes a GPU kernel or proves runtime support/speed.

Two400-second-bound operation comparisons were prepared on physicalGPU0 and
GPU2, under `preparation/attention_operation_v32/`. They replay the same actual
BF16 inputs through native Triton pagedNHD/block16 and installed FlashInferFA2
single prefill, with original scale/masks and FP32 QK reduction. Five native CPU
API/layout/lease checks pass. Ten warm and ten256MiB-evicted calls alternate
backend order, recording CUDA-event and synchronized wall times. The fixed
rounding-aware contract is pinned before either candidate. These screens
cannot qualify runtime decode, wholeADK accuracy or sustainedMFU. Both V32
attempts stopped before attention execution: Torch returns a bare UUID string,
whereas the lease includes `GPU-`. Original failures and16 source pins per
architecture are retained under `failures/attention_identity_v32/`.

V35 compares canonical UUID bits and records the original representation;
12 CPU guards preserve rejection of other cards and architectures. Both GPU
jobs close successfully, in119.46/124.13seconds. All four native/candidate
FP64 controls pass, but FlashInferFA2 is slower: warm local/global calls are
1.486/19.642ms versus native0.612/7.808ms on5090, and2.275/44.131ms versus
native1.036/10.309ms on4090. Evicted measurements agree. The
[operation readout](preparation/attention_operation_v35/readout.json) stops
this candidate before a whole-model trial.17 source pins per architecture,
identity evidence, sampled tensors and original logs are retained; an
independent CPU audit checks tensor hashes and recomputes all eight FP64 RMS
errors. No decode, model-quality or MFU improvement is claimed.

The six actual QKV/MLP input matrices now also have original represented-weight
FP64 projection oracles at M128 and M8192. All12 cases and48 independent scalar
`math.fsum` checks pass. The
[oracle receipt](preparation/projection_FP64_actual_v33/manifest.json) retains
the source and tensor hashes; its raw tensors remain on the artifact disk.
This is CPU reference preparation, without a GPU projection candidate result.

V37 prepared one bounded projection operation comparison on each ofGPU0/2:
native Marlin, native TritonW4A16, and an explicit BF16-rounded represented-weight
cache. The [prospective contract](preparation/projection_operation_v37/prospective_contract.json)
binds original int4/group32 FP64 references, the rounding-aware computation
budget, FP32 accumulation, M128/M8192 and the same64 actual rows/all columns.
26 native CPU guards pass, including fused-weight order and outlier coordinates.
Each job has23 source pins and a420-second limit. The original queue validation
rejection for external manifest paths is preserved; byte-identical small local
manifest copies now supply queue source snapshots, while workers verify the
original external inputs and oracle bytes. Both V37 jobs stopped before
projection execution at native model-parallel initialization: the required
current vLLM configuration context was missing. Failures and23 source
snapshots per architecture remain in `failures/projection_config_v37/`.

The V39 correction supplies actual native `VllmConfig`/CUDA-device metadata
throughout a real world1 NCCL context, with cleanup on initialization/body
failures. Three CPU lifecycle cases fail before the correction; all eight
projection regressions then pass in the pinned image, without initializing
CUDA. Both corrected jobs are queued under `preparation/projection_operation_v39/`,
with25 source pins each and the original input/numerical/timing/resource
contract. Both V39 jobs now close successfully in40.61/28.24seconds. All12
cases per architecture pass for native Marlin, TritonW4A16 and the explicit
BF16 weight cache. An independent CPU recheck verifies72 FP64 comparisons,
48 candidate/native comparisons and both saved-tensor hashes. The
[projection readout](preparation/projection_operation_v39/readout.json) stops
Triton as consistently slower. BF16 cache gains are shape-dependent, with
regressions including wide-MLP M128 on4090; a blanket cache is not justified
alongside its extra3.75GB/card KV-capacity cost. Eager timings include launch
effects and do not establish CUDA-graph ADK gains. No whole-model trial follows.

The trace reader passes three CPU cases for overlap, annotation exclusion,
matrix-shape correlation and device identity. Reanalysis preserves the original
six V8 traces' kernel counts, summed durations and interval unions exactly;
no GPU control is repeated. DP workers share the TP rank in filenames, so
actual GPU kernel metadata determines physical-device attribution.

The [batch-invariance source audit](preparation/batch_invariant_source_audit_v24.json)
records original native Python source hashes. Marlin's Python path has no
explicit handling of the flag; Humming passes it to its compute configuration.
That observation does not establish compiled CUDA behavior or Gemma4 support.
The flag is not enabled. A prospective
[represented-weight cache plan](preparation/represented_weight_cache_prospective_plan_v24.json)
retains the existing FP64 tolerances and quality gate before any implementation
or GPU evaluation. Its extra3.75GB per replica must fit alongside the original
model, graph and KV allocations; isolated GEMM speed cannot establish ADK MFU.

The user clarified that quality means accuracy without degradation, rather
than preserving every previously correct answer. The new
[paired accuracy analysis](preparation/paired_accuracy_v36/analysis.json)
verifies both original output hashes and all1,501 checkpoint/prompt/routing/
decoding matches, without inference or regrading. It reports Newcombe's paired
score intervals and exact McNemar tests; gains and losses both count.
Seven published interval fixtures plus12 contract/regression cases pass.
Aggregate accuracy changes by **+0.133 percentage points**, with an approximate
95% interval of **−0.897 to +1.165 points**, and McNemar p=0.8974.
Math/code/retrieval changes are−0.076/+1.829/0points; none establishes a decline.
The verdict is **inconclusive**, rather than failure due to answer swaps or
proof of equivalence. Eighteen identical retrieval outcomes do not establish
zero uncertainty. Per-benchmark simultaneous intervals prevent pooled gains
from concealing a supported decline. These intervals condition on this pair
of runs; serving variability has not been measured by repeated runs.

The [research and protocol](preparation/paired_accuracy_v36/research_protocol.json)
separates sampling variability, batch-dependent greedy numerics, and quality.
No positive loss allowance has been silently selected: the current margin is
zero. A practical non-inferiority margin requires justification before a
future candidate evaluation; nonsignificance alone cannot qualify it. Repeat
matched A/A and A/B serving runs only for a proposed best configuration or
unresolved variability, with fixed prompts/decoding and a predeclared count.
Repeated copies of an item do not increase the independent item sample size.
Original per-case receipts and output records remain unchanged.

A [read-only host diagnostic](preparation/host_reclaim_diagnostic_v38.json)
uses58 original V21 samples inside the post-warm-up interval. Over116.60seconds,
the cgroup reaches159.997GiB under its160GiB cap; counters record13.20million
scanned pages,12.75million direct-scanned pages and1.06million file-refault
events. These are event counts, not unique bytes or measured bandwidth.
This establishes active memory reclaim during inference, without proving its
runtime cost. The preload already uses the documented disable/freeze/enable
GC sequence. A bounded native-only RAM comparison is a useful next diagnostic;
it must retain the original weights, batch, generation and compaction policy.

The native-only RAM188 V40 comparison now closes with exit0 in538.40whole-job
seconds. The same240-second warm-up and120-second profiled interval records
**22.0804–22.1856% useful MFU**, with minute lower bounds18.63%/25.46%,
41,893.9 uncached prefill tokens/s and9,529.7 sampled tokens/s. Completed calls
yield3,771.8 generated tokens/s. Six boards average1,978.46W/237.42kJ; aggregate
DRAM read/write are1,628.81/328.47GB/s.31 summaries stop naturally at17K and
context/task errors remain zero. The
[closed audit](preparation/native_ram188_profile100_w240_m120_v40/closed_audit.json)
verifies66 source pins,33 hardware artifacts,94/94 successful server samples
and all six DRAM/PCIe coverage witnesses. The observed host peak is182.79GiB,
with no memory-limit/OOM events or CPU throttling. Direct-scanned pages fall
from V21's12.75million to192; measured memory PSI is0.278% some/0.0086% full.
I/O PSI is22.17% some/1.04% full. Dynamic tool histories prevent attributing
the entire MFU difference causally to the RAM cap. This is a short diagnostic,
without sustained50% or model-quality qualification.

The V40 profile still attributes45.87–52.40% of raw kernel time to attention
and37.46–44.10% to Marlin. The native SDK log remains in the raw run's private
temporary directory; a byte-preserving read-only export is retained as
`vllm_native_retained.log`. It confirms full uniform-decode graphs are already
captured, alongside piecewise graphs. Missing full-graph capture is therefore
not an explanation for the remaining gap.

V44 tests actual paged decode at batch128, with64 original query rows repeated
into physically disjoint contexts, original masks/scales and contexts1..8192.
16 CPU guards pass; native controls pass both eager and CUDA-graph checks.
The [CUDA-core decode readout](preparation/decode_operation_v44/readout.json)
stops that candidate: under graph replay local attention is roughly6–8times
slower, while global attention gains are small/absent. On4090 the candidate's
maximum excess errors0.06654/0.08857 exceed the unchanged0.0625 bound; that
failed job and all partial tensor outputs remain retained. No tolerance changes
or whole-model trial follow.

The [native-path scope correction](preparation/decode_path_scope_erratum_v48.json)
applies to both V44 and V46: their native calls omitted the optional scratch
buffers and therefore selected **Triton2D**, despite original result text
saying3D. Production supplies16 FP32 segments and selects3D for decode batches
up to128. Original receipts remain intact. Their FP64 numerical checks still
apply, but their timing comparisons do not establish gains over production.

V46 completes a different operation candidate: FlashInferFA2 tensor-core decode,
with local page indices omitting only whole pages masked by the original
512-token sliding window. No KV values are repacked; no second RoPE is applied.
Five focused CPU checks prove the retained suffix and API binding; native
source pins explicitly disable FP16 QK reduction. The same FP64/graph/resource
contract applies. Both attempts and27 source pins per architecture are
[retained](preparation/decode_tensorcore_window_v46/readout.json). The5090
passes;4090 global attention again fails the unchanged maximum-excess bound
(0.08857 versus0.0625). Local cold graph replay is tied/slower than2D, while
global gains over2D are modest. This candidate is not promoted.

V47 completes one native-only CPU scheduling diagnostic. Forked actor
and tool children receive positive niceness5; serving and preload-parent
priority, CPU affinity, batch, precision, sampling and budgets remain unchanged.
Seven real fork/isolation/deadline/priority tests pass, including verification
that two fresh children change priority once and leave their parent unchanged.
Actual child priority/affinity is recorded in retained actor logs. This tests
whether many runnable tool processes delay serving inside the shared24CPU
pool. It retains RAM188,240warm+120seconds and all original observations, with
70 source pins and no sustainedMFU or quality promotion. The
[closed audit](preparation/native_ram188_actor_nice5_profile100_w240_m120_v47/closed_audit.json)
verifies all70 source pins,33 hardware artifacts,98/98 server samples and1,014
actual child-priority records. Its120-second interval yields20.150–20.182% MFU,
37,452 uncached prefill tokens/s,8,981 sampled tokens/s and3,621 completed
generation tokens/s at1,872.75W/224.73kJ. Aggregate DRAM read/write are
1,581.93/304.67GB/s.39 natural summaries finish at17K without context/task
errors. Host memory again reaches the188GiB cap with12.23million directly
scanned pages; dynamic tool histories prevent attributing the lower MFU to
priority alone. There is no evidence to promote nice5 over the default0.

V48 completes the corrected production3D versus2D comparison on both GPU types.
The actual original ModelConfig reports8Q/1KV and padded head size512; native
source confirms threshold128 and16 FP32 segments. Four CPU checks verify the
real call signature and all scratch layouts. The same original inputs, FP64
limits, disjoint contexts, graph/evicted timing and bounded resources apply.
Its [prospective contract](preparation/native_decode_3d_2d_v48/prospective_contract.json)
requires authentic late32K and full-model checks before any promotion. Both
attempts close successfully in14.54/13.72seconds, with33 source pins each.
The [readout](preparation/native_decode_3d_2d_v48/readout.json) finds local2D
cold graph replay1.79times faster on5090 and1.35times on4090; all native3D/2D
FP64 gates pass. Global2D is slower on5090 and improves only about2% on4090,
so no global replacement follows. No local kernel change is deployed yet.

V49 correlates launch APIs with the six original V40 GPU timelines, including
copies as device activity. Three CPU cases pass, and the CPU-only job closes
in12.58seconds. Its [readout](preparation/launch_gap_v49_readout.json) attributes
76–89% of activity-free gap time to the interval before the matching host API
starts. On5090 this is49–51% of the short trace span;4090 is21–28%. Matching
coverage is89–96%, with no invalid-clock pairs. These profiler-affected spans
do not establish whole-window CPU overhead, root cause or an achievable gain.
V52 adds matching launch-thread CPU scopes after four focused CPU checks;
its CPU job closes in17.95seconds. The
[closed audit](runs_launch_gap_v52/closed_audit.json) proves all original V49
numeric attributions unchanged. The largest400–600ms gaps overlap only about
0.4–0.6ms of the next execute annotation, with copy/to operators taking tens
of microseconds. These scopes leave the preceding wait unexplained; they do
not establish a long Torch operator or prove CPU scheduling as the root cause.

The [V50 token-budget audit](preparation/native_token_budget_occupancy_v50.json)
uses only original fully enclosed V40 steps. Median query counts are110–118;
only0.5–0.8% of5090 steps reach8192 queries, versus2.9–13.6% on4090. No replica
preempts. Increasing the token cap alone is therefore not the first experiment.

V51 completes a fixed-global768 native ADK comparison with physicalGPU lane counts
`[192,192,64,64,64,192]`, matching the5090/4090 layout. This shifts work toward
the5090s' measured speed and unused KV capacity. The server sequence ceiling
becomes192; original P8192,API6,RAM188,24CPU,240warm+120seconds,profile100,
checkpoint, BF16 KV, sampling and prepared priority0 fork worker are retained.
Six invalid-layout guards and16 existing dispatch/deadline checks pass. The
[prepared experiment](preparation/native_b192_64_global768_profile100_w240_m120_v51/admission_decision.json)
has93 source pins; it does not inherit quality or sustainedMFU qualification.
Its exit0 receipt reports17.4447–17.4518% MFU,29,558.3 uncached prefill tokens/s,
9,780.1 sampled tokens/s and4,095.9 completed generation tokens/s. Six boards
average1,807.03W/216.84kJ;34 natural summaries finish at17K with no context/task
errors. MFU falls while completed-generation throughput rises relative to V40;
dynamic request/cache histories prevent assigning a causal speedup. Retain this
as a provisional throughput/energy alternative, without adopting it as an MFU
improvement. The V56 CPU profile readout closes in13.86seconds. The
[independent audit](preparation/native_b192_64_global768_profile100_w240_m120_v51/closed_audit.json)
verifies93 source pins,33 hardware artifacts and94/94 server samples. Host
memory reaches187.99GiB, with1.61million directly scanned pages, no CPU
throttling or OOM, and23.06% some/2.77% full I/O pressure.

The [V54 analytical bandwidth check](preparation/global_decode_roofline_v54.json)
uses exact original FP64 query rows and V48 cold graph timings. The independent
global BF16 caches imply1,073,745,920 valid KV bytes per operation and8 useful
attention FLOPs per valid KV byte. Their logical-byte rates are81.5%/81.2% of
the recorded5090/4090 clock/bus bandwidth. This is an operation estimate,
without a physical-counter measurement or full-model hardware-ceiling claim.
Independent requests increase KV traffic alongside arithmetic; multiple verified
tokens can instead reuse a KV read.

V53 therefore completes a CPU-only screen of the installed native ngram proposer
on the original1,501 QAT functional output records. Its
[prospective contract](preparation/ngram_offline_v53/prospective_contract.json)
fixes four draft tokens and lookup bounds2..5, with no model invocation or
serving change. Future target tokens only score proposals and never enter their
input. This conditional oracle excludes verification/CPU/padding costs and is
not a speedup forecast or ADK quality result. Three native function controls
run before analysis; all pass. The job closes in4.85seconds with all1,501 items
and original output/source hashes verified. Conditional target decode tokens
per modeled pass are1.35 for math,1.83 for code and2.02 for retrieval, pooled
about1.40. The [closed audit](runs_ngram_oracle_v53/closed_audit.json) retains
every source and result. This modest functional estimate does not justify a
large ADK speculative trial by itself. Actual ADK token coverage, compatibility
and verification costs remain unknown. The useful-FLOP observer continues to
reject speculative serving until accepted-prefix/rejected-work accounting is
proven. All24 admitted CPUs have distinct physical core IDs, and scheduler-delay
counters are disabled.

V57 tests12 CPUs for serving and12 for actors/tools, preserving native B128,
API6,P8192,RAM188,precision and generation. Real CPU regressions cover the
owned PID-namespace guard, affinity validation, child/tool inheritance and
parent restoration. Its
[closed audit](preparation/native_cpu12_server12_actor_b128_profile100_w240_m120_v57/closed_audit.json)
verifies96 source pins,33 hardware artifacts,102 successful server samples,
568 serving-thread affinities at setup and843 actor-start affinities. These
are snapshots, not continuous affinity proof. The120-second measurement yields
11.1162–11.1368% MFU,18,662.3 uncached prefill tokens/s,6,708.2 sampled tokens/s
and3,912.3 completed-call generated tokens/s at1,423.64W. Ten natural summaries
finish within32K with no context/task errors. Host usage averages15.73 CPU
cores, with63.45% some/18.58% full I/O pressure. This negative result does not
support fixed CPU partitioning; subsequent native runs retain shared24 CPUs.

V60 completes a CPU-only upstream suffix-cache screen with eight draft tokens,
depth24 and six independent caches following original GPU routing. Only other
responses completed before each request starts enter its cache; future tokens
only score proposals. Three native controls pass. The
[readout](preparation/suffix_offline_v60/readout.json) reports conditional target
tokens per modeled decode pass of1.51 math,2.11 code and2.40 retrieval, pooled
1.57. These exclude proposal/verification/padding costs and do not establish
ADK throughput, quality or MFU. The17 source pins and upstream license are
retained. Only the original CPU suffix module was compiled, in a private
artifact directory; no Arctic plugin or additional model is installed. Native
[configuration evidence](preparation/native_async_speculative_compatibility_v65.txt)
shows this vLLM version rejects explicitly combining suffix decoding with async
scheduling, or disables async when left automatic. No GPU speculative trial
or useful-FLOP accounting change follows from this CPU screen.

V64 completes a native600-second measurement after240 seconds of warm-up, retaining
B128 per GPU,API6,P8192,RAM188,shared24 CPUs,QAT weights,BF16 KV and the adaptive
17K compaction trigger under the32K ceiling. Torch trace configuration is
removed; Nsight DRAM/PCIe, NVML power and useful-step observations remain.
The [admission record](preparation/native_b128_ram188_CPU_tokens_w240_m600_v64/admission_decision.json)
binds94 sources. Read-only counters distinguish the original owned serving
processes from actor/tool CPU consumption using process birth-time and cgroup
guards. At most one eligible long, non-streamed call per actor attempt requests
native prompt/output token-ID metadata. Invalid metadata is retained and never
retried or counted as coverage.23 actual-SDK runtime checks and nine focused
CPU-observer/discovery checks pass. These observations preserve sampling and
include their overhead; they do not imply an uninstrumented benchmark.

The [closed audit](preparation/native_b128_ram188_CPU_tokens_w240_m600_v64/closed_audit.json)
verifies94 source pins,21 hardware artifacts and a complete600-second interval.
Useful MFU is16.1258–16.1444%, with one-minute lower bounds11.08–24.28%.
Uncached prefill is28,624.8 tokens/s; sampled output including unfinished calls
is8,297.8 tokens/s, and completed-call output is5,616.0 tokens/s. Six boards
average1,865.37W/1,119.22kJ; aggregate DRAM read/write are1,528.20/263.28GB/s.
All six power/DRAM/PCIe coverage checks pass.173 summaries complete naturally
within32K, with no context failures or further17K-trigger backoff. All944 selected
long-call token traces validate,710 finishing inside the measured interval;
all are actor calls. This selected corpus is not coverage of every model call.

This run is **invalid for sustained qualification** because31 workers fail
during native snapshot extraction. Every failure and its actor-log hash is
[retained](preparation/workspace_extract_failures_v64.json); these setup errors
do not establish model-accuracy degradation. The sampled598.88-second host span
averages20.62 CPU cores:5.64 for original serving processes and14.98 for other
container work, with zero CPU throttling/OOM kills. I/O pressure is64.92% some,
7.34% full. A separate [read-only sample](preparation/serving_IO_evidence_v65.json)
catches engine/API processes waiting in ext4 journaling. It does not attribute
waits to a particular file or quantify their whole-job throughput cost.

A setup-admission candidate limits only concurrent native workspace setup;
batch128 inference, native commands/timeouts, model and sampler remain unchanged.
Blocking file locks release after the original baseline commit and on errors.
33 actual-SDK runtime/process checks pass, plus six CPU-attribution checks.
Before any GPU trial, V72 validates gzip CRCs and tar headers for the six affected
original archives without extracting or modifying them. All twelve commands
pass in13.80seconds; original sizes/inodes/mtimes remain unchanged. The
[V72 closed record](runs_archive_integrity_v72/closed_audit.json) binds the
original archive hashes and validation commands. V73 queues eight setup slots
with batch128 per GPU, the same V64 observations and240warm+120 measured seconds.
Its [admission record](preparation/native_setup8_b128_w240_m120_v73/admission_decision.json)
binds123 sources and a1200-second outer bound. Actual waiting/acquisition/release
events are retained in each actor log. It leaves inference/tool/grading
concurrency unrestricted after setup and retains the original command timeout.
The candidate remains unqualified until its bounded real-ADK comparison closes.

The V73 queue command from the repository root is:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/native_setup8_b128_w240_m120_v73/job.json
```

The [V73 closed audit](preparation/native_setup8_b128_w240_m120_v73/closed_audit.json)
now verifies a clean120-second screen:15.2009–15.2439% useful MFU,24,863.5 uncached
prefill tokens/s,9,199.5 sampled output tokens/s and4,500.2 completed-call output
tokens/s.43 summaries finish at17K without context/task errors. Board power is
1,915.04W/229.81kJ; DRAM read/write are1,837.10/280.23GB/s. Observed peak host
memory is156.22GiB, with29.35% some/6.09% full I/O pressure over117.44 sampled
seconds and no CPU throttling.2,508 actual gate events cover all eight slot IDs.
Release timestamps follow descriptor close, so small timestamp overlaps cannot
be interpreted as concurrent ownership. The short screen is clean; it does
not yet establish that V64's later extraction failures are resolved. Different
trajectories and intervals prevent claiming a causal MFU gain over V64, and
neither sustained performance nor quality is qualified.

V77 captures all31,485 original local/global Q/K/V and native-output rows,
including the short final prefill chunk, in82.64seconds with14 source pins.
The [capture receipt](runs_full_attention_capture_v77/closed_audit.json) retains
original inputs/outputs and keeps large tensors on Alex.23 native-Torch CPU
capture/runner checks pass. V79 independently verifies those tensor bytes and
computes FP64 references at64 original rows spanning the complete prefix.
Its [closed CPU record](runs_full_prefix_FP64_v79/worker/completion.json) closes
in7.83seconds. The raw global maximum-error test still fails0.07095 versus0.0625;
that failure remains intact. The previously declared V31 representation budget
passes, with maximum excess0.04151 and RMS0.001607. No tolerance changes follow.

V81 repeats production3D versus2D decode on the actual31K tensors,128 physically
disjoint contexts, original valid lengths and masked partial final-page slots.
Eleven CPU reference/page-layout/signature tests pass. Both GPU jobs close with
all unchanged FP64 gates passing in17.20/13.53seconds,16 source pins each. The
[long-context readout](runs_long_decode_3d_2d_v81/readout.json) finds cold graph
local2D1.63times faster on5090 and1.25times on4090. Global2D is slower on both,
so its original policy stays in place. Four actual-backend CPU selector tests
pass. V87 queues a full-model ADK120-second screen against the original V73
setup8/B128 configuration, changing only the local selector through a checked
worker-extension import. It retains32K/adaptive17K, QAT/BF16, original sampling,
all hardware observations and no Torch trace; it is not quality-qualified.

The [V87 closed audit](preparation/local2d_setup8_b128_w240_m120_v87/closed_audit.json)
now verifies156 source pins and all six worker policies. Its clean120-second
screen measures16.9316–16.9489% useful BF16-reference MFU,28,568.5 uncached
prefill tokens/s,9,673.8 sampled tokens/s and4,979.4 completed-call output
tokens/s. Board power is1,970.83W/236.50kJ; DRAM read/write are1,904.00/272.54GB/s.
All55 natural summaries complete at17K, with no context/task errors. These
dynamic trajectories do not establish a causal speedup or model quality.
V91 queues the same configuration for240 warm-up plus600 measured seconds,
with an1800-second outer bound and182 source pins. The longer interval also
checks the later extraction failures that a short screen cannot rule out.
Its [admission record](preparation/local2d_setup8_b128_w240_m600_v91/admission_decision.json)
retains the cost bound and qualification limits. From the repository root:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python \
  benchmarks/training_perf/gpu_queue.py enqueue \
  benchmarks/inference_records/performance/e2b_qat_20261017/preparation/local2d_setup8_b128_w240_m600_v91/job.json
```

V80 separately executes the exact installed GPU ngram integer matcher on CPU
for60 retained ADK actor calls, ten fully enclosed measured calls per original
replica. Three native controls pass; the job closes in22.69seconds. Its
[readout](runs_actual_ADK_ngram_v80/worker/readout.json) finds38,017 original
decode tokens over18,156 modeled passes, or2.094 tokens/pass, with four drafts
and ngram bounds2..5. Future target tokens only score proposals; the retained
corpus contains original model calls and no grader data. This conditional ratio
excludes target verification, compilation/padding and serving costs, and is not
actual acceptance, throughput, quality or MFU proof.

V86 queues one original actor prompt to check native GPU-ngram/QAT/async
compatibility with detailed native acceptance metrics. It uses the same single
GPU0 capture launcher, a12-sequence ceiling, eager mode and at most128 naturally
stopped greedy tokens; no draft model or plugin is installed. Five input guards
pass. The [prospective record](preparation/GPU_ngram_compatibility_v86/prospective_contract.json)
distinguishes this diagnostic from ADK performance and accuracy. Native
[acceptance metrics](https://docs.vllm.ai/en/v0.30.0/features/speculative_decoding/acceptance_metrics/)
provide per-step accepted/proposed counts; these still need reconciliation with
actual committed positions and stop/cancellation handling before useful MFU can
be counted. The original observer continues to reject speculative serving.

The [V86 closed audit](runs_GPU_ngram_compatibility_v86/closed_audit.json)
verifies15 source pins and native async compatibility. It emits128 tokens,
with79 verification steps and49 accepted drafts. Native GPU-ngram serving
automatically falls back from the baseline V2 runner to V1; any future timing
must include that cost. Native acceptance statistics precede stop/length
trimming, so they cannot be substituted for committed useful tokens or MFU.
The single selected prompt, eager mode and greedy cap establish neither ADK
accuracy nor throughput.

V96 adds a separate opt-in speculative observer without changing the original
guard. Its committed cursor consumes native EngineCore outputs after stop/length
trimming rather than optimistic scheduled positions or raw acceptance counts.
The [29 CPU checks](preparation/spec_ledger_v96_CPU.txt) cover cached/chunked
prefill, accepted/rejected drafts, two in-flight steps, cancellation, preemption,
ID reuse, out-of-order results, length/EOS tails and independent reconciliation
against response totals. They are lightweight fixtures, not native GPU proof.
The [bounded native witness](preparation/spec_positions_witness_v96/prospective_contract.json)
queues four eager calls on the original V86 actor prompt, with caps128/1/2/17
and actual cached-prefix accounting. Its19 local source pins are retained;
an initial queue-validation failure before job creation is preserved. No
speculative useful MFU or quality is qualified yet. The
[sampling audit](preparation/GPU_ngram_ADK_sampling_v97.json) checks direct and
extra-body parameters in all60 retained actor calls: temperature0.2/top-p0.95,
with no non-default min-p/logit-bias. This does not validate future requests.

The [V98 syscall audit](preparation/serving_syscall_witness_v98_audit.json)
binds380 read-only samples of19 owned serving processes during V91 warm-up,
entirely before its measured interval.41 samples are blocked in writes:32 to
the rank0/1 step ledgers and9 to the native server log.39 show journal waits;
two show a log-FD position lock. These snapshots identify actual blocking calls,
not a whole-window stall fraction or speedup. V101 changes only step-ledger
storage through a subclass of the original observer: preallocated MAP_SHARED
JSONL retains complete writes after SIGKILL and requires no userspace buffer or
per-step file-extension syscall. Unused slots are valid zero-work intervals.
The original six-rank reader passes independent totals in the
[six CPU cases](preparation/mmap_ledger_v100_CPU.txt); an initial small-fixture
failure remains retained. The [short ADK comparison](preparation/mmap_ledger_local2d_setup8_w240_m120_v101/admission_decision.json)
queues the V87 configuration,240warm+120 measured/1200s outer, with187 source
pins and128MiB per-rank preallocation on Alex. Original arithmetic, sampling,
native server logging and all hardware observations are preserved. Neither
performance improvement nor sustained50% is established by this preparation.

The optional [quality-retention proposal](preparation/quality_retention_proposal_v41.json)
uses [MLPerf's high-accuracy score convention](https://github.com/mlcommons/inference/blob/master/Submission_Guidelines.md)
as a suggested practical rule for future validation, alongside paired intervals
and matched repeats. It permits a small loss and is awaiting human preference;
the current zero-loss statistical analysis remains unchanged. It does not
retroactively qualify V16 or change competition settings.

The [quality research follow-up](preparation/quality_research_v93.md) explains
why sampling variation, batch-dependent numerics and task accuracy need separate
checks. The current1501-item comparison remains inconclusive. No positive
loss allowance, new evaluation run or inference setting is introduced.

Completion requires a clean600-second interval after warm-up with useful MFU
above50%, including all ten one-minute windows, prefill/generation rates,
board power/energy and DRAM/PCIe counters. Full matched QAT quality checks must
support accuracy non-inferiority under a declared statistical protocol;
functional proxy results do not establish ADK task accuracy. The goal remains active.
