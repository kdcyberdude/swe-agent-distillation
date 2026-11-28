# Gemma 4 31B vLLM: useful MFU above50%

The target is useful dense-equivalent BF16/FP32-accumulate MFU **strictly above50%**
over600 continuous post-warm-up seconds, including all ten one-minute windows.
Track uncached prefill, generation excluding the first token, complete wall
throughput, six-board power/energy, and per-GPU DRAM/PCIe bandwidth over the same
interval. GPU busy percentage is a separate observation. Original QAT weights,
BF16 activations/KV, natural stopping,32K context and quality gates remain binding.
The user selected **[native agent/SWE workload including long replies](preparation/native_SWE_long_reply_acceptance_v1.json)** as the
final acceptance workload. It retains original actor sampling, generation caps,
tools and closed-loop dynamic histories. A retrieval replay or short natural
reply result cannot satisfy this acceptance condition.

The [prefill-first native screen](preparation/prefill_first_native_closed_audit_v1.json)
passes all8public/repeat,18frozen, six retained reference, cache, KV, CPU feedback,
fixed attention installation and hardware-coverage gates. Its120s native-agent
window reaches **33.1455–49.2111% useful MFU bounds**,5812.92prefill and152.58output
tokens/s, with2263.25W mean six-board power and271590.56J observed board energy.
Aggregate DRAM read/write is1806.98/153.43GB/s; the
[compact readout](preparation/prefill_first_native_compact_readout_v2.json)
also retains PCIe units, whole cold-model cost and interrupted task outcomes.
The preceding four-column screen was20.1781–34.7184%; different dynamic histories
and separate engines make that comparison provisional. No native task-quality,
useful near32K, warmed600s or final50% qualification follows from either screen.

The [current paired CUDA profile](preparation/value_columns_profile_closed_audit_v2.json)
confirms actual optimized-kernel replay on all six GPUs. Its
[phase attribution](preparation/value_columns_profile_phase_analysis_v1.json)
separates target forward, target vocabulary head and full assistant proposals;
assistant-head Python markers do not execute on graph replay, so a standalone
assistant-head time is unavailable. The original observer failure remains in v1.
[Clock-validated call metadata](preparation/value_columns_profile_capture_context_v1.json)
bounds overlapping prompt lengths at1285–3760tokens. This growing-history trace
does not characterize near32K service. The
[aligned pipeline analysis](preparation/value_columns_pipeline_cadence_CPU_v1.json)
matches26 complete passes across all six stages, requiring four native Marlin
projections per actual layer and a unique ordered query-sequence alignment.
Captured paired decode has a median304.38ms pipeline span despite about24ms of
summed stage/head/proposal kernel unions;1K prefill spans378.22ms with about373ms
of corresponding kernel work. The [figure](value_columns_pipeline_cadence_v2.png)
retains the distinction: intervening time can include other batches, transfers
and synchronization, so it is neither GPU idle nor an isolated critical-path
measurement. This is the prior policy's trace, not the new policy's performance.
The bounded
[discarded-draft proposal screen](preparation/partial_prefill_native_closed_audit_v2.json)
now passes after18guard and5controller regressions and an installed-native CPU
probe. It omits only proposals for unfinished singleton prefill chunks, whose
draft IDs the native scheduler discards; target sampling, final/decode proposals,
KV and all three feedback messages remain. All original numerical gates pass,
and1022omissions match the independently reconstructed scheduler ledger,
including315chunks whose prompt lengths match the original frozen inputs.
The [first attempt](preparation/partial_prefill_native_startup_failure_v1.json)
failed before engine readiness because the wrapper renamed the native
`input_batch` keyword. Its source and logs remain retained; the corrected exact
keyword startup call passes the installed CPU probe before the second GPU run.

The [current short readout](preparation/partial_prefill_native_compact_readout_v2.json)
is32.6609–49.0221% useful MFU,5735.34prefill tokens/s and154.76decode tokens/s
excluding first samples. Mean six-board power is2256.85W, observed energy
270821.98J and aggregate DRAM read/write1844.78/152.26GB/s, all with full coverage.
Frozen CPU-feedback history replay takes21.736s versus22.929s before the omission
policy, across separate cold engines. Dynamic native120s MFU is similar/slightly
lower, so a native speedup is unqualified. The longest completed reply is889tokens
and maximum completed combined context13998tokens; these are insufficient for
the final long-context qualification.

The [warmed native diagnostic](preparation/partial_prefill_warmed_closed_audit_v1.json)
has closed with exit0 in1072.11seconds and complete numerical/runtime/hardware
coverage. After300s warmup its600s useful MFU bounds are **47.3632–52.0943%**;
the conservative bounds do not prove50%. Full-wall uncached prefill is7979.395
tokens/s and decode excluding first samples107.918tokens/s. Mean six-board power
is2581.76W, integrated board energy1.54906MJ and DRAM read/write1840.41/172.79GB/s.
The [compact readout](preparation/partial_prefill_warmed_compact_readout_v1.json)
and [ten-minute table](partial_prefill_warmed600_v1_minutes.csv) retain all exact
windows, PCIe units and whole cold-model time/energy1057.41s/2.33622MJ. Seven of
19attempted tasks completed, one resolved,12were interrupted and none errored.
Among wholly contained calls, longest reply is2450tokens and maximum completed
combined context27378. A successful boundary-crossing call returned4073tokens;
the old logs cannot place its individual query work within the window. None of
these observations establishes useful near32K or native task-quality/no-loss
qualification.
The original closed18frozen/cross6 controls were reused with identical helper
hashes; a fresh eight-response public startup/repeat canary preceded actors.
No old responses or timings entered the measured run.

Every minute's current call-level bounds straddle50%: requests crossing the
minute receive no lower credit in either adjoining minute. Their intervals are
mathematically valid but too broad to resolve the target. A bounded
[native progress-recording screen](preparation/progress_native_closed_audit_v1.json)
has closed successfully after19integer/protocol and7controller regressions plus installed
native CPU callback conservation over24virtual sequences. It records original
dispatches and accepted native commits, and only adds the native API response ID
to a private frozen runtime's logs. An exact logging-only runtime adapter keeps
the original baseline source provenance immutable while startup separately checks
the actual copied runtime. All26 fresh control token sequences and138 native API
counts/FLOP totals/causal intervals match actual callback commits. Its
[short readout](preparation/progress_native_compact_readout_v1.json) gives minute
bounds32.5575–33.1707% and36.0546–36.6678%, each about0.61percentage points wide
and nested inside the original call bounds. Whole120s completed-API work is
34.6127%; no successful call crosses the run's start/end boundaries, while
cancelled/unfinished work receives no credit. The older possible-work upper
bound remains50.3436%. This short growing-history result does not replace the
warmed measurement. Original API work bounds remain, and new bounds must nest
within them. Rejected,
draft, padded, cancelled or unmatched work earns no credit. Target arithmetic,
sampling, verifier, workload, peak and FLOP definition remain unchanged.

The [600-second work-window auditor CPU replay](preparation/progress_windows_retained_CPU_v1.json)
now reproduces all138 preserved real API ledgers and both qualified120s minute
bounds exactly. Ten separate synthetic regressions cover strict integer50%
(equality fails), all ten minutes versus a good average, incomplete deadlines,
boundary steps without prorating and containment within the original call bounds.
The pure auditor can report600s and ten minute windows; it does not supply a new
600s measurement or qualify hardware, context occupancy, model or task quality.

CPU allocator replays with the retained26114-block pool found preemption at
16requests/32768combined tokens and at18requests near32K. A14-request prefill-first
prototype completed the same native64-token ledgers without preemption through
32768combined tokens, leaving3041blocks at its peak. These are integer capacity
observations, not GPU/model or performance qualification: larger actual input/graph
buffers can reduce the available pool. The
[closed demand analysis](preparation/partial_prefill_warmed_request_availability_v1.json)
measures11.664mean active API requests, with all12active for70.18% of the600s.
The [next bounded proposal](preparation/native14_proposal_decision_CPU_v1.json)
therefore considers14 resident requests and actors to test additional pipeline
occupancy beyond the current12-resident limit. Extra pipeline occupancy is a
hypothesis requiring actual memory, numerical, protocol and observed-work gates;
no14/16/18-request GPU job is admitted.
The [production14 CPU check](preparation/fourteen_installed_CPU_v2.json) now passes
all42 virtual64-token outputs and original integer FLOP totals through the actual
native allocator/callbacks at24576,31489 and32704prompt tokens. Constructor inverse
AST checks, truthful14-request dispatch records and unchanged feedback methods pass;
native feedback construction uses stubbed CPU stream/group boundaries and verifies
14 generation slots, six FIFO slots on receivers and zero on the last rank.
[Seven controller regressions](preparation/fourteen_controller_tests_CPU_v1.json)
cover launch bindings, restoration and preactor memory denial. Actual all-six KV
pools must each contain at least24097blocks before agents run.
Preparation is currently held by [missing retained inputs and a new shared queue
pause](preparation/fourteen_storage_preflight_missing_v1.json), observed after the
previous screen closed. The first installed CPU attempt failed before scheduler
execution because the assistant config was absent; its failure is retained in v1.
The successful CPU replay used only the exact2357-byte upstream-hash config in a
temporary fixture, with no assistant weights downloaded. The SSD is mounted read/write;
the reason for the absent experiment directories is unknown. No14-request GPU
performance, numerical quality or50% result is claimed, and the queue remains paused.
Queue checks occur at admission/completion/failure with local completion events;
no availability notification service is enabled.

An earlier native600s diagnostic reached33.8855–36.8418% useful MFU,
including a4124-token reply and32066-token completed context. Its MTP4 quality
remains unqualified: a later cold engine lost original-correct GSM340 before
enabling the proposed scheduling change. A closed cached-kernel A/B/A control
reproduces that regression by changing the selected compiler configurations.
The later cache-pinned singleton and CPU feedback screens pass their short
numerical gates; no service configuration is promoted.
That earlier diagnostic used native mixed batches, including prefill and decode
in one model batch. Later numerical-preserving singleton-prefill/paired-decode
runs use a different batching policy; their results do not isolate actor count.
The [closed scheduler comparison](preparation/MTP4_warmed_shape_cadence_CPU_v2.json)
retains that distinction.
The [closed600s performance diagnostic](preparation/cast_sustained_diagnostic_closed_audit_v1.json)
now passes provisionally at **51.3092% conservative useful MFU**, with every
minute above50% (minimum50.0844%). Six-board mean power is2631.75W and observed
energy1.57905MJ; DRAM read/write is1422.65/166.89GB/s. Natural measured-response
phase rates are9105.33prefill tokens/s and25.9521decode queries/s excluding first,
with the final straddling reply included in those phase rates. Exact600s work,
power and counters retain their own fixed bounds. [Minute chart](cast_sustained_diagnostic_v1_minutes.png)
and [CSV](cast_sustained_diagnostic_v1_minutes.csv) include all ten windows.

The overall goal remains unfinished. The [completed finite quality audit](preparation/cast_quality_coverage_complete_v1.json)
qualifies all1501 unique first responses and preserves all1458 originally correct
cases. This qualifies the existing cast policy; it does not qualify later MTP,
batching or feedback changes. The finite coordinator closed successfully;
its receipts remain under `/alex/gemma_swe_artifacts/31b_mfu50_20261018/quality_finite_v1/`.
No default service or system configuration is promoted.
The explicit32K goal requires measured useful long-context work near the32,768
combined token budget. A configured ceiling or independent short segments are insufficient.

The [near32K diagnostic checker](preparation/qualify_cast_mfu50.py), covered by
[three CPU regressions](preparation/final_qualification_checker_CPU_v1.json),
requires all1501/all1458 quality obligations, exactly matching image/checkpoint/
placement/settings, actual completed work, the fixed600s and all ten minute
counter/power windows, source archives and whole cold-model energy. Strict50%
thresholds use integer FLOP counts against the unchanged1124.1TFLOP/s reference;
exactly50 cannot pass through floating-point rounding. Incomplete evidence
is explicitly rejected. After complete quality, it performs one final read-only
checkpoint identity read before writing a combined qualification receipt;
earlier provisional and failed records remain unchanged. Primary completion
review is still required. Its scope is the near32K short-reply diagnostic; even a
passing combined receipt does not certify the native agent/SWE goal.

The [natural-history concurrency diagnostic](preparation/natural_pipeline_admission_decision_v1.json)
compares native serial/concurrent singleton model batches/native serial with
the same six retained actor histories and natural2048 cap. It preserves the
cast policy and heterogeneous partition, requires the unchanged frozen numerical
gates and captures power/DRAM/PCIe. This bounded replay is a cheaper scheduler
screen before native closed-loop qualification; actual reply lengths are reported.
It completed all18 replies, with counts373/63/89/292/1282/31 in every phase and
unchanged token/text/finish/top5/logprob comparisons. Observed concurrent phase
MFU was9.65153%, output throughput30.4903tokens/s and conservative gain1.34134x.
The [original failed audit](preparation/natural_pipeline_closed_audit_v1.json)
remains unqualified: the controller omitted the required `budget_exhausted`
summary field, interrupting observer cleanup after the responses. The
[separate response-evidence recovery](preparation/natural_pipeline_completed_response_recovery_v1.json)
preserves exit1 and the missing collector-exit receipt; it certifies completed
response comparisons and observed phase coverage only. The field fix changes
no inference arithmetic. Five regressions now exercise actual native observer
cleanup on success and numerical/cache/preemption failures.

A [bounded native six-agent diagnostic](preparation/native_parallel_admission_decision_v1.json)
has [closed successfully](preparation/native_parallel_closed_audit_v1.json). Its120s window includes real task setup,
dynamic tool histories, native sampling,16K output cap and official grading.
Eight controller tests and an [actual launch-boundary CPU check](preparation/native_parallel_actual_launch_boundary_CPU_v1.json)
pass. It preserves the selected129 original task inputs and records each lane's
admission. This is a short diagnostic with a600s whole-job limit; no full-corpus,
native task-quality or final sustained MFU claim is made.
Its [native completed-call bounds](preparation/native_parallel_bounds_CPU_v1.json)
pass six CPU cases for complete, crossing, unfinished and invalid work. The
independent auditor retains whole-window and minute bounds, full-wall prefill/
generation rates, latency histogram observations, real task outcomes, actual
worker/scheduler policy and matching power/DRAM/PCIe. It does not infer matched
per-request phase rates from equal aggregate histogram counts.
The [compact native readout](preparation/native_parallel120_compact_readout_v1.json)
records **11.3596–18.9788% useful MFU bounds**,48 completed replies/6192 generated
tokens,2001.37 completed uncached prefill tokens/s and51.6 completed output
tokens/s over full wall time. Six-board mean power was1739.04W and observed
energy208684.86J; aggregate DRAM read/write1871.40/86.13GB/s. NVML PCIe
RX/TX retain native reported kB/s units in the receipt. The maximum completed
natural reply was766tokens. Six tasks were interrupted at the planned cutoff,
with zero task errors and no completed/resolved task; this is not task-quality
evidence. Actual prompts ranged1731–11245tokens, so the short startup/growing
history window neither proves useful near32K occupancy nor characterizes a
warmed600s run. Its bounds are below50%; no matched gain against the older
serial600s baseline is inferred.
The [warmed native measurement](preparation/native_warmed_closed_audit_v1.json)
closed successfully with the same inference policy and original six native agent lanes:
300s uninterrupted warmup, followed by one600s wall window. It retains original
sampling,16K reply caps, tools, compaction and finite task order; tasks do not
repeat to fill the window. Two targeted CPU deadline/identity cases pass.
The private native collectors have a1100s bound and the whole queue job1600s.
An [independent auditor](preparation/audit_native_warmed.py) checks the exact
300+600s boundaries, all ten minute work/power/DRAM/PCIe windows and actual
context/reply lengths. Short exhaustion, configured context and unfinished work
cannot certify the target. CPU feedback, MTP and decode coalescing stay disabled
in this baseline. All ten minute power/DRAM/PCIe windows have full coverage.
The result is **13.8101–16.5140% useful MFU**,82 wholly contained replies,
2276.845 uncached prefill tokens/s and51.1733 output tokens/s over full wall time.
Six-board mean power is1863.78W and observed energy1.11827MJ; DRAM read/write
is1817.02/83.58GB/s. Native NVML PCIe RX/TX is9405883.69/1472358.86reportedkB/s.
Prompt median/max is18416/24918tokens; the largest completed combined context
is25525 and the longest completed reply2928tokens. This is a valid600s native
diagnostic below50%, without useful near32K or task-quality qualification.
All six tasks were interrupted at the planned deadline; none completed or errored.
Whole cold-model time/observed board energy is1031.92s/1.71152MJ, excluding host power.
The [closed300s warmup analysis](preparation/native_warmed300_closed_prefix_v2.json)
shows six HTTP requests active for290.04s, mean5.858requests. Tool idle time
alone does not explain the low MFU. Its [work split](preparation/native_warmup_work_split_CPU_v1.json)
attributes96.97% of completed useful FLOPs to prefill including the first sample;
that is a work fraction, not an elapsed-time attribution.

The [cast-preserving native mixed-batch canary](preparation/cast_batch_canary_admission_decision_v1.json)
has [closed and independently qualified](preparation/cast_batch_canary_closed_audit_v1.json).
All30 public answers and repeats pass, with up to4requests in actual model
batches and complete counter/observer cleanup. It tests the original six math/code
companions plusGSM85/408/340, twice, with original natural caps and host-only
public graders. Six CPU cases verify first-loss/repeat/cache/preemption/missing-
batch rejection and actual observer cleanup. Native batches may combine real
requests to reuse weights; this differs from the passing isolated-request replay.
The [serial/mixed6/serial long-history gate](preparation/cast_mixed_history_closed_audit_v1.json)
stopped after12responses at the original top5/logprob5e-4 gate. All six greedy
token/text/finish sequences match, including the1283-token natural reply, but
all six have probability differences from generated position0. Actual model
batches contain up to3requests. The [failure diagnosis](preparation/cast_mixed_history_probability_failure_v1.json)
preserves the first differences and complete observer closure; it does not locate
the causal layer/kernel or establish native sampling quality. No serial-after
phase or qualified speedup follows. Older default-compiler B6 failures remain
failed and no arithmetic/public-quality/frozen-logprob tolerance is relaxed.

A [bounded current-policy profile](preparation/cast_decode_profile_closed_audit_v1.json)
now closes successfully after five CPU checks and actual frozen-normalizer/Docker validation.
It preserves the passing singleton model batches, cast policy, heterogeneous
partition, natural2048 caps and all original frozen gates. One native CUDA/Nsight
range delays256worker iterations then captures32steps: five1024-token prefill
steps and27singleton decode steps per rank. All18 natural responses pass the
original frozen comparisons; queue wall time is427.16seconds. The
[phase attribution](preparation/cast_profile_phase_analysis_v1.json) joins runtime
APIs by process identity and correlation ID, then uses their containing native
NVTX ranges. Projection/attention counts match every layer pass on all six ranks;
host clock anchors agree within736ns. [Phase CSV](cast_profile_phase_costs_v1.csv)
retains the separate costs. Decode Marlin costs2.13ms per12-layer5090 pass and
2.36–2.98ms per7–9-layer4090 pass. The last stage additionally averages1.77ms
per captured vocabulary-head call; those calls sit outside the context ranges
and are not assigned an invented phase. Prefill Marlin durations on5090 stages0/1
are88.33/86.88ms versus50.99ms on stage5, with contemporaneous clocks and NCCL
overlap retained. This does not establish causal contention or pure transfer
cost. Instrumented timing does not qualify MFU or speedup, and no live source or
default serving setting changes.
The [CTA resource analysis](preparation/cast_NCCL_Marlin_resource_conflict_v1.json)
proves that native Marlin and broadcast CTAs cannot share an SM: Marlin reserves
101376bytes; NCCL reserves98560bytes on5090 or96384bytes on4090; each SM has
102400bytes. Marlin's grid equals the physical SM count. Identical prefill
kernel/launch signatures have240calls on each5090, but total duration onGPU0/1
is1.732/1.704timesGPU5. Up to three NCCL grid CTAs overlap in the capture. This
is a concrete residency conflict, not a whole-model root cause. The
[unchanged-operation causal calibration](preparation/NCCL_Marlin_causal_closed_audit_v1.json)
closed in36.49s with all18 outputs identical. Its prospective100ms-stall test
failed the original50ms/2x/50ms-overlap gates; those gates remain failed.
Median1024-row projection time was1.8154ms with pending NCCL versus1.1022ms
after communication completed and1.0863ms standalone. The one-row projection
showed no slowdown. The smaller1.647x effect suggests an extra CTA wave, but
does not prove that mechanism or qualify a model speedup. These are repeated
calibration rows, with no useful32K or SWE MFU credit. The first CPU analysis's
architecture-specific allocation assertion failure and source remain retained.
The [private grid-reservation follow-up](preparation/Marlin_grid_probe_closed_audit_v1.json)
closed exit1 at its first reserved-prefill output mismatch. Both170-block host
adapter checks match native exactly. The166-block projection while NCCL is
pending took1.1053ms versus1.8159ms for170blocks in the same first rotation;
actual kernel durations were1.0150/1.7251ms, both fully overlapping NCCL.
But11520/5505024 values differ, maximum0.0078125, so the24-case screen stops
at case16 and all prospective optimization gates remain unqualified. Source,
partial outputs, traces and failure remain retained; no serving change follows.
The [post-hoc FP64 diagnosis](preparation/Marlin_grid_FP64_diagnostic_v1.json)
uses the original represented inputs/weights and independently scalar-checked
reference. Native/candidate normalized RMS errors are0.001981190/0.001981169,
with identical99th/99.9th-percentile and maximum errors. Of changed values,
5824 are closer and5696 farther from FP64. These byte differences alone do not
prove an accuracy or model-quality loss; this diagnostic selects no new
tolerance and does not replace the failed prospective gate.

The [fresh native/MTP/native long-history screen](preparation/MTP_history_closed_audit_v3.json)
closed in501.43s with four responses and a failed frozen numerical gate.
It uses retained SWE sessions0/4 with4101/25585 prompt tokens and natural2048
reply caps. All three engines use the same native async scheduler and effective
1024-token budget inside the original2048-token capacity. A first candidate
token/text/finish/top5/logprob5e-4 difference stops candidate requests; the final
fresh native control still characterizes startup drift. All phase counters and
cold-model board energy are retained. This short screen cannot establish task quality,
the full corpus, sustained MFU or the final native SWE result. The prepared v1
was never admitted; its sources/receipts remain, and v2 adds graceful child
termination on timeout and queue signals. The [v2 attempt](preparation/MTP_history_closed_audit_v2.json)
completed native373/1283-token replies, then failed before MTP startup because
the next process could not bind the reused port. It generated zero candidate
responses. V3 declares three distinct ports and tests the actual phase specs
and frozen launch commands. The original failure and all first responses stay.
Native-before completed373/1283 tokens; MTP and native-after each completed the
same first373-token reply before their frozen probability comparison failed.
All three first replies have identical tokens/text/finish, but both MTP and the
fresh native negative control differ in top-five probabilities. The
[cold-engine diagnosis](preparation/MTP_cold_probability_variation_v4.json)
therefore does not attribute this variation to MTP alone. Matching190 cached
Python programs across native engines does not prove identical selected kernels
or workspaces. No model speedup or quality loss is established by this screen.
The [read-only autotune-winner comparison](preparation/MTP_cold_autotune_winner_comparison_CPU_v1.json)
now identifies34 different selected configurations among125 matching native
cache keys, including reduction block and warp-count changes. Timing metadata
is excluded from that count; complete original objects/hashes remain retained.
This is a concrete cold-engine difference, but does not identify which changed
kernel executed at the first probability divergence. A future cross-engine
control must account for selected configurations, not just Python code hashes.

The [retained mixed-batch scheduler join](preparation/cast_mixed_final_prefill_geometry_v1.json)
also shows that combining requests changed prefill chunk geometry. Session0's
last prompt batch contains5tokens in the serial control versus1024total tokens
in the mixed run; session4's own last chunk changes1009to81. Five of six final
total batch sizes differ, and all six differ in either own-chunk or batch size.
This identifies an additional control to test: preserve original prefill chunks
while batching decode-only requests. Scheduler counts do not prove physical
kernel shapes or the causal operator; the prior probability gate remains failed.
The [selective-prefill admission screen](preparation/prefill_single_history_closed_audit_v1.json)
closed in399.98s after14 scheduler/controller CPU cases and an exact-image check
using an actual native Request. It preserves one-request1K prefill chunks while
allowing native decode-only batches from six concurrent real requests. Before
dispatch, it rejects a candidate batch containing prefill and another request.
Each step records the selected request's original token state and actual guard
decision. A successful screen requires all18 original frozen replies, all six
prefill chunk signatures matching both serial controls, and actual multi-request
decode batches. It cannot qualify through a singleton fallback. The
[independent cumulative-input auditor](preparation/audit_prefill_single_history.py)
has [five CPU regressions](preparation/prefill_single_history_auditor_CPU_v1.json)
for changed chunks, false counters, mixed prefill and missing decode batching.
All model kernels/precision, feedback handling and original task acceptance stay;
only scheduler admission changes. The bound is1300s, with unchanged power,
DRAM/PCIe and cold-model energy collection. All18 frozen response comparisons
and all original prefill chunks pass, but every actual batch is singleton.
The mandatory batching gate fails; no qualified gain is claimed.

The [bounded decode-coalescing follow-up](preparation/prefill_coalesced_history_closed_audit_v1.json)
closed in309.34s after12 responses. Independent reconstruction proves447
decode batches of two or three requests, unchanged prefill chunks, nine native
empty deferrals and the original six-step feedback cadence. All six candidate
replies retain identical tokens/text/finish/top-five IDs. One session4
probability at generated position276 changes by0.015625, exceeding the original
5e-4 gate; the run stops before the final serial phase. Mixed-phase power
coverage is0.994319, also below its0.995 gate. Neither raw timing nor identical
greedy replies qualifies this candidate's quality or performance.

The [CPU feedback transport calibration](preparation/feedback_transport_closed_audit_v1.json)
passes all24 original byte comparisons and its prospective local timing/trace
checks. With the native170-block Marlin grid unchanged, median1024-row projection
time is1.80006ms with pending NCCL versus1.06934ms with pending CPU/Gloo feedback
and1.08163ms after communication completes. Actual CPU work remains pending at
compute start; both message schemas and payload bytes are verified after all
copies/waits. This uses transport sentinels and repeated calibration rows,
not native sampling values or useful SWE/32K work. It establishes a local
mechanism; full-model ordering, CUDA events, abort handling and performance
still need a separate controlled test. No default transport changes.
The [first bounded full-model integration](preparation/CPU_feedback_history_closed_audit_v1.json)
closed exit1 in340.83s. Its six native and six CPU replies have identical
tokens/text/finish/top-five probabilities, and both completed phases have full
counter coverage. Observed server prefill is8353.39/9375.96tokens/s and decode
25.9040/25.9286queries/s. The final phase never starts: its mode-change RPC
drains an inference tensor outside PyTorch inference mode. The
[exact traceback and diagnosis](preparation/CPU_feedback_phase_switch_root_cause_v1.json)
are retained. A single inference-mode decorator fixes the drain context;
an actual native CPU regression creates inference tensors and reproduces that
RPC boundary. The [separate corrected run](preparation/CPU_feedback_history_admission_decision_v2.json)
is queued with the same1300s bound and original gates. No whole-model gain is
qualified from the incomplete first comparison.
It compares serial native/CPU/native feedback
in one engine, keeping singleton batch geometry and all18 original frozen
response gates. Actual installed CPU consumer checks preserve six-slot rotation,
abort filtering and failed-receive propagation; three controller cases pass.
The CPU receiver waits actual work, enqueues H2D, then records its CUDA event;
host buffers remain alive through DMA. A single bounded sender preserves
D2H/sample dependencies and FIFO message order. Original scheduler cadence,
empty dispatches, model kernels and precision stay. Collective phase changes
drain previous transfers; per-rank sends/receives/consumes must match.
The [corrected comparison](preparation/CPU_feedback_history_closed_audit_v2.json)
now passes all18 frozen responses and all numerical/protocol/power/counter gates.
All five receivers consume each of2137two-message CPU transfers. Native-before,
CPU and native-after walls are94.535/93.471/93.276s: conservative gain0.99791x,
so no speed improvement is established. The native repeat's9356.33prefill tokens/s
matches CPU9370.58; the initial8336.75control does not establish a transport gain.
CPU phase board power/energy is1246.85W/116.54kJ versus1369.79W/129.49kJ and
1397.41W/130.34kJ in the two native controls. These are matched short-phase
observations; whole-job energy and native SWE performance remain separate.

The [four-draft trial](preparation/MTP4_native_admission_decision_v1.json)
stopped before readiness/zero responses because the existing local assistant
helper explicitly permitted only one draft. The
[first local exception](preparation/MTP4_native_startup_root_cause_v1.json)
is retained. A separate four-draft helper preserves every topology/precision/
verifier guard and leaves the one-draft helper intact. The
[actual constructor and exact worker-create CPU proof](preparation/MTP4_local_config_installed_CPU_v1.json)
passes; six targeted controller/helper cases pass. The
[corrected bounded trial](preparation/MTP4_native_closed_audit_v2.json)
closed successfully, using one engine for the original eight public/repeat checks followed, only on
success, by120s real SWE agents. It retains the standard native verifier,
official assistant, original target weights/BF16 and accepted-work FLOP counting.
The [compact readout](preparation/MTP4_native120_compact_readout_v2.json) records
21.5633–30.2194% useful MFU bounds,67 completed replies/13377 accepted generated
tokens,3734.64 uncached prefill tokens/s and111.475 output tokens/s over full wall
time. Maximum completed reply is1900tokens; maximum completed combined context
is15765. Draft acceptance is67.9343%; proposed/rejected tokens earn no useful
FLOPs. Six-board mean power is1897.49W and observed energy227.70kJ, with DRAM
read/write1461.19/114.10GB/s. Short dynamic histories do not establish a matched
speedup. The [warmed successor](preparation/MTP4_warmed_closed_audit_v2.json)
closed successfully: the unchanged original canary precedes300s native warmup
and600s/all ten minute work, power, DRAM and PCIe windows. Four targeted CPU
regressions and actual frozen launch normalization pass, including a separate
observer clock that excludes canary time. Completion uses a local filesystem
event; routine GPU/status polling is disabled.
Its [compact readout](preparation/MTP4_warmed600_compact_readout_v1.json) records
**33.8855–36.8418% useful MFU**,278 completed replies/54264 accepted generated
tokens,5722.69 uncached prefill tokens/s and90.44 output tokens/s over full wall
time. Six replies exceed1024tokens; the longest is4124tokens. One completed
request reaches32066combined tokens, establishing observed useful near32K work.
Six-board mean power is2207.99W and observed window energy1.32480MJ; DRAM
read/write1407.13/133.84GB/s. All ten hardware/power windows pass, but the50%
criterion fails. Ten tasks were attempted, four completed, zero resolved and six
interrupted at the planned cutoff, with zero task errors. These outcomes do not
qualify native task quality. The [comparison CSV](native_warmed_MTP4_comparison_v1.csv)
keeps dynamic work mixes and unfinished quality obligations explicit; the
[minute CSV](MTP4_warmed600_minutes_v1.csv) retains all ten MFU bounds.
The [bounded scheduling screen](preparation/MTP4_isolated_history_closed_audit_v2.json)
stopped at its third public canary: original-correct GSM340 returned6 rather than4.
Request isolation was still disabled, and no long-history comparison ran.
The proposed scheduler composes the existing
source-guarded singleton admission with MTP4 while retaining native placeholders,
decode eligibility and seven slots. Four controller/four auditor CPU cases and
the installed native callback/three wrapper checks pass. Original first CPU
failure and its source remain retained. The later cache-pinned screen below
exercises actual candidate runtime and all18 unchanged numerical gates;
no native600s successor is automatic.
The [first output comparison](preparation/MTP4_canary_first_output_divergence_CPU_v1.json)
finds LP differences at prefill position0 and an earlier0.25logit margin becoming
a tie at generated123. The [closed-cache comparison](preparation/MTP4_cold_canary_autotune_comparison_CPU_v1.json)
finds40different selected configs between the earliest passing/failing MTP4
engines, or34against the later warmed engine, among130common native keys.
This is correlation, not the first internal divergence or a proven cause.
The [predeclared A/B/A diagnostic](preparation/MTP4_cache_control_closed_audit_v1.json)
closed successfully in478.45s. It seeds only private cache JSON using the complete
earliest passing/failing choices, retaining all original cache bytes and failures.
Three controller/four auditor CPU regressions and the actual installed native
loader checks for260configs pass. Each cold canary keeps the original prompts,
caps, public grades, repeat and5e-4 gates; A1/A2 failures stop the study, and B is
a planned negative control. Independent audit confirms exact source-output
reproduction: A1/A2 pass all eight canaries and B reproduces the original wrong
GSM340 reply, with all130 selected choices retained. This establishes a causal
effect of the selected cached kernel configurations on this regression. It
does not identify the first internal operation or qualify full MTP4 quality.
The [cache-pinned singleton screen](preparation/MTP4_cached_isolated_history_closed_audit_v2.json)
then passes all eight public/repeat and18 frozen replies with unchanged
token/text/finish/top5/logprob gates. Serial/concurrent-singleton/serial phases
take32.718/29.858/32.753s, a conservative1.0958x gain. Its concurrent phase
MFU is22.5825%; this short replay does not qualify native performance.
The [three-message CPU feedback adapter](preparation/MTP4_CPU_feedback_native_consumer_CPU_v1.json)
passes installed native consumer/abort/draft-update byte checks, FIFO/D2H ordering,
third-message failure propagation and inference-tensor RPC draining on CPU.
The [closed GPU screen](preparation/MTP4_CPU_feedback_history_closed_audit_v3.json)
also passes all26 replies and the three-message protocol. Its three frozen
phases all use six concurrent singleton requests, changing only GPU/CPU/GPU
feedback transport. Phase times28.842/26.457/28.964s give a matched1.0901x CPU
feedback gain. All513 middle-phase and3738 native-phase sample/count/draft
transfers are consumed by every receiver. The120s native SWE phase reaches
20.2426–28.3828% useful MFU,3551.94 uncached prefill tokens/s and83.5 output
tokens/s over full wall time. Mean six-board power is1849.50W and observed
energy221.94kJ; the maximum reply is1416tokens. None of six tasks completes or
errors before the planned cutoff. This is insufficient evidence for a warmed
50% successor or task-quality promotion. The first independent audit failed on
`120.00000000000728 == 120`; that failure is retained. The recovery verifies
the constructed deadline and exact120-billion-nanosecond interval from the same
closed data, without a GPU rerun or arbitrary floating-point tolerance.
The [reused trace cadence analysis](preparation/cast_pipeline_cadence_CPU_v1.json)
finds non-NCCL kernel interval unions covering28.34–37.29% of the old1.977s
mixed capture despite almost continuous all-kernel occupancy. Its five1K
prefill chunks are interleaved with27 singleton decode passes; adjacent decode
head starts are a median5.217ms apart. This old nonMTP trace supports testing
pipeline occupancy, but does not measure current MTP4 behavior or establish a
hardware limit. Routine GPU polling remains disabled; queue checks occur at
admission/completion/failure and job completion uses filesystem events.
The first [twelve-slot screen](preparation/MTP4_lanes12_closed_audit_v1.json)
lowered physical engine capacity to1K and stopped at its fourth public canary:
GSM831 returned294 rather than324. No frozen replay or SWE task was admitted.
Its first responses, failed source pins and logs remain under `MTP4_lanes12_v1/`.
The [read-only cache binding](preparation/MTP4_lanes12_kernel_bindings_CPU_v2.json)
identifies124 active new tuning keys. All124 kernel function bodies match an
original passing kernel body, while capacity-dependent performance hints changed;
the original130 filename keys did not pin these active choices. This does not
identify the first internal cause of the831 answer regression. The next candidate
preserves2K allocation/compile geometry and uses the supported native1K dispatch
parameter with twelve slots. Its native14336-token conservative KV reservation
stays intact; the earlier9.22x conditional1K capacity calculation is not credited
to this variant. Original public/frozen/cross-configuration gates still apply.
That [2K-capacity screen](preparation/MTP4_lanes12_closed_audit_v2.json) passes all
numerical gates but fails the prospective more-than-six-resident-request check.
Its [completed-window recovery](preparation/MTP4_lanes12_native_completed_window_recovery_v1.json)
retains valid120s work/power/counters:15.6914–30.1304% useful MFU,
2739.66 prefill/113.91 output tokens per full-wall second,1716.75W and206.01kJ.
Twelve native task lanes execute, with at most six GPU-resident requests and
eight queued requests; none of twelve tasks completes or errors at the cutoff.
The [actual native CPU reproduction](preparation/MTP4_lanes12_waiting_first_installed_CPU_v1.json)
isolates an admission-order bottleneck. With the same observed26114-block pool,
twelve requests and either8193- or31489-token prompts, seven1K dispatches admit
one request under running-first singleton admission versus seven when native
waiting admission is tried first. The allocator, source-guarded native callback
body, MTP bookkeeping and dispatch bound remain intact.
The [GPU waiting-first screen](preparation/MTP4_lanes12_closed_audit_v4.json)
then admits all twelve resident requests and passes all8/18/retained6 numerical
comparisons. Fixed concurrent-six replay time is26.332s versus29.039s in the
preceding configuration, with unchanged replies; serial brackets remain32.7s.
Its native120s result is still only12.4321–26.0871% useful MFU,
2186.60 prefill/84.7833 output tokens per full-wall second,1631.18W and195.74kJ.
These dynamic histories do not establish a causal actor speed regression or
gain. A warmed successor is prepared on CPU but is not admitted on this evidence.
The [bounded MTP4 profile](preparation/MTP4_decode_profile_closed_audit_v1.json)
closed successfully in289.88s with all8/18/retained6 numerical comparisons passing.
Its32 captured iterations contain16 five-query target forwards and16 empty-context
calls per rank. [Process-safe attribution](preparation/MTP4_decode_profile_phase_analysis_v1.json)
finds4.31–5.13ms of target-forward kernel intervals per pass,1.676ms for the
target vocabulary head and4.669ms for the inclusive assistant proposal onGPU5.
The target head already uses one tensor-core GEMM per five-query pass. Assistant
head NVTX does not execute during CUDA graph replay, so no separate head cost is
claimed. NCCL kernel time includes waiting and cannot be read as transfer time.
The [launch-geometry readout](preparation/MTP4_attention_geometry_CPU_v1.json)
joins the capture to three resident requests. Global attention takes1.09–1.13ms
per layer with255registers/thread, compared with0.057–0.062ms for local attention.
A bounded singleton32Q/4KV/global512/page32
[M32-tiling proxy](preparation/query5_geometry_proxy_closed_audit_v1.json)
closes in13.39s after14CPU checks. All five eager/graph native-byte and paired
FP64 cases pass, but every timed case is slower. At31485 positions its graph
time rises1.866→4.558ms warm and1.878→4.595ms after256MiB eviction; M32 is rejected.
Its four repeated KV groups come from retained E2B BF16 inputs and are explicitly
not actual31B activations. A separate
[native16-segment proxy](preparation/query5_segments_proxy_closed_audit_v1.json)
closes in13.44s, retaining nativeM16 and kernel bodies. Its near31K graph operation
is6.31x faster warm and5.81x after eviction. Splitting the KV scan changes reduction
order: q5 output bytes differ, while its prospectively declared paired FP64 and
native-difference gates pass. The previous M32 gates remain intact.

The [actual31B capture](preparation/actual_attention_capture_closed_audit_v2.json)
then closes in114.33s. One unchanged31489-token retrieval12 prompt runs through
the native eager QAT/BF16 TP1PP6 target without MTP; rank0 retains all firstglobal5
KV and85 selected post-norm/RoPE query/output rows. Five CPU hook regressions and
the actual installed-worker startup boundary precede it. A first container-path
import failure stops before model loading and remains retained. This eager input
collection is distinct from compiled MTP serving and earns no quality/speed claim.
The [two-architecture operation screen](preparation/actual_attention_operation_closed_audit_v1.json)
passes ten actual-input cases on each of5090/4090: page boundaries18/32/33,
257/8193 contexts, and q1–5 at31489 positions. Original scale/causal/softcap,
BF16 inputs/outputs and FP32 native segment reduction stay. Each native/candidate
operation passes the predeclared FP64 RMS≤.0078125, representation-excess maximum
≤.0625 and paired-native RMS≤.015625 gates; q1–4 remain byte exact. Largest16
outliers and the different original prefill-grouping outputs are retained.

| Actual31B singleton global q5,31489 positions | Native graph ms | Segmented graph ms | Native/segmented |
| --- | ---: | ---: | ---: |
| 5090 warm |1.8678|.2966|6.297x|
| 5090 after256MiB eviction |1.8788|.3231|5.816x|
| 4090 warm |1.9983|.3522|5.674x|
| 4090 after256MiB eviction |2.0090|.4073|4.932x|

Short18/32/33 contexts are slower or unchanged; these are operation timings,
not whole-model speedups. The first
[original26-response/cross6 MTP4 screen](preparation/MTP4_attention_screen_closed_audit_v1.json)
passes the response comparisons but fails its positive-selection witness:
all six workers report zero candidate launches. Its266.83s run earns no candidate
quality or gain qualification. The
[actual installed backend CPU reproduction](preparation/MTP4_attention_native_backend_root_cause_CPU_v1.json)
finds the selector error without a new model load: BF16 `auto` KV still passes
expanded K/V scale views, while the original selector required them absent.
The [corrected backend fixture](preparation/MTP4_attention_native_backend_fix_CPU_v2.json)
selects the candidate under BF16/`KVQuantMode.NONE`, forwarding the scale views
unchanged. Eleven fallback argument identities, four scratch rejections and
original exceptions are also checked on the installed image.

The [serving-layout operation repeat](preparation/actual_attention_operation_closed_audit_v2.json)
retains all ten cases on both architectures with native physicalB,H,N,2D KV,
view strides131072/1024/32768/1 and the native expanded scale arguments.
All original operation gates pass. Near32K warm graph timings are
1.8684→.2947ms on5090 and1.9973→.3538ms on4090; eviction ratios are5.840x/4.903x.
The earlier contiguous-layout receipts remain separate. The
[corrected bounded model screen](preparation/MTP4_attention_screen_closed_audit_v2.json)
closes with exit1 in264.13s at the unchanged retained-reference comparison.
[Positive selection recovery](preparation/MTP4_attention_selection_and_identity_recovery_CPU_v1.json)
uses its already-retained startup witness: all six ranks selected the candidate
(6/6/3/3/6/11 host launches). Public8 and within-engine18 repeats pass, but the
[cross-reference comparison](preparation/MTP4_attention_first_response_divergence_CPU_v1.json)
finds logprob/top-five drift in all six histories. Five replies keep exact tokens
and text; the1285-token reply diverges at923 and becomes1283 tokens. No old
threshold is relaxed. The attention candidate is not promoted or admitted to
native actors/full-quality/sustained work; operation accuracy alone does not
establish model response preservation. All partial responses and failures remain.
The [conditional stage-service analysis](preparation/MTP4_stage_service_heuristic_CPU_v1.json)
also separates target costs from the final rank's head/proposal work; its partition
and attention-scaling scenarios ignore prefill/communication/memory/quality changes
and are not serving-speed or MFU predictions.

The [native decode-pair preparation](preparation/MTP4_decode_pairs_launch_CPU_v1.json)
retains original attention and arithmetic. It admits at most two already-prefilled
MTP requests per model batch, keeping each request at≤5 queries and all prefills
singleton1K. At most five native empty steps align a lone ready decode with a
future partner; native callbacks/eligibility and the1K budget remain intact.
The [installed native CPU proof](preparation/MTP4_decode_pairs_installed_CPU_v3.json)
uses the actual26114-block allocator and async callbacks with virtual results
delivered six steps later. Singleton and paired modes complete the same64-token
ledger for each of six or twelve requests; a separate8193/32-token mixed case
retains singleton prefills. These native step counts are not timing evidence.
The first GPU attempt completes all original8/18/cross6 comparisons and126actual
2×5 batches, then fails an obsolete observer assertion requiring singleton
batches. Its exit1 and incomplete closure remain failed. A separate
[numerical recovery](preparation/MTP4_decode_pairs_numerical_recovery_CPU_v1.json)
qualifies retained response comparisons, without copying responses or timings
into later runs or claiming a performance gain.

The [closed native12/120s paired diagnostic](preparation/MTP4_pairs_native_closed_audit_v2.json)
passes fresh8public/repeat/cacheA130/loaded placement/KV/MTP/runtime/hardware
checks and references the unchanged recovered controls. It measures
**16.5958–31.1618% useful MFU**,2904.82prefill tokens/s and106.7output tokens/s,
with1929actual2×5 batches and twelve resident requests. Mean six-board power is
1686.09W, observed energy202330.44J; all DRAM/PCIe windows have coverage.
Longest reply is1106tokens, largest observed prompt11117. This startup interval
does not establish warmed performance, near32K or quality preservation over the
full corpus. The prior startup attempt was interrupted by an orderly host
shutdown/Docker service stop; [raw shutdown evidence](preparation/MTP4_pairs_native_shutdown_interruption_v1.json)
is retained separately from the earlier SSD incident.

A [warmed paired successor](preparation/MTP4_pairs_warmed_closed_audit_v1.json) closes successfully:
300s uninterrupted warmup and600s measurement, including all ten minute
work/power/DRAM/PCIe windows. Nine targeted CPU tests cover the real twelve-lane
deadline, observer clock, configuration and failure restoration. Exact numerical
controls are reused; a fresh original public canary precedes actors. No kernel,
precision or sampler changes are included. Its independent600s/all-ten-minute
hardware/runtime audit passes, but useful MFU is only**18.5056–23.3470%**,
with3099.27prefill tokens/s and74.5617output tokens/s. Mean six-board power is
1747.14W and integrated energy1.04828MJ; all minute power/DRAM/PCIe coverage
passes. There are146wholly contained replies, longest2038tokens, and largest
completed combined context26063. Fifteen tasks are attempted, three complete,
none resolves, and twelve are interrupted with zero errors. No minute lower
bound exceeds50%; near32K and task-quality obligations remain open.
The [twelve-slot CPU feedback proof](preparation/MTP4_lanes12_CPU_feedback_native_consumer_CPU_v1.json)
also passes native CPU abort/draft mapping at slot11 and reversed twelve-slot
indices, exact three-message ordering, inference-buffer drains and failure
propagation. The [closed GPU/CPU/GPU paired-history screen](preparation/MTP4_pairs_CPU_closed_audit_v2.json)
passes all short numerical comparisons and actual three-message consumption on
every receiving GPU. The matched replay improves by1.09147×:27.6083/25.1736/27.4763s.
Its native120s result is17.6214–31.8739% useful MFU,3099.48prefill tokens/s,
102.9167output tokens/s and1748.02W mean board power. This does not establish
warmed performance or full quality. The original auditor incorrectly required
a receive queue on the sender rank; its failed receipt is retained. Four new
regressions and the installed native constructor prove six receiver slots on
ranks0–4 and zero on rank5. Runtime and numerical observations were not rerun.

The [first generated-sample capture](preparation/first_sample_capture_closed_audit_v2.json)
then closes with fresh8public/repeats, unchanged serial6/cacheA references,
106actual native mixed batches and six independently mapped input/logit pairs.
All six mixed cases already differ in BF16 hidden states before the target
output projection, including a candidate projection with only one row. An
output-head-only change is therefore insufficient. First top-five logprob
differences are0.1245–0.3091, and the original frozen gate remains failed.
CPU checks exercise native sampler row gathering and both logits dtypes without
changing returned objects or RNG. Captures synchronize execution and earn no
serving speed/MFU claim. The [closed six-stage capture](preparation/pipeline_capture_closed_audit_v1.json)
maps all72 session/phase/rank rows, verifies original prompt positions and last
input token IDs, and matches final-stage output to pre-head input exactly.
All six cases first differ at rank0's output: embedding plus layers0–11.
Relative RMS differences there are0.22–1.10%; this localizes the first affected
pipeline stage without identifying an individual kernel. The original mixed
frozen gate remains failed.
The [retained native Marlin comparison](preparation/native_Marlin_M1_M1024_retained_comparison_CPU_v1.json)
also confirms batch-shape-dependent rounding with identical represented BF16
input rows and native weights:16–35 differing words of5376, maximum absolute
difference0.0078125. That layer15 operation is separate from the first stage
and does not establish the first causal kernel in the captured model.
Full quality, native task quality and the sustained50% goal remain open.

The [smaller-dispatch native CPU proof](preparation/small_budget_native_CPU_v4.json)
preserves actual allocator/async callbacks and completes all64-token ledgers
with256-token singleton prefills and pure decode pairs. Five controller and
independent geometry regressions pass. A bounded GPU screen compares original
six-history1024/256/1024 dispatches with CPU feedback throughout, fresh public
canaries, unchanged numerical gates and retained references before any native
agent run. The [closed rejection](preparation/small_budget_rejection_closed_v1.json)
passes eight public/repeat cases and the original six retained references,
then fails all six256-token frozen comparisons. Five keep identical tokens/text;
session4 first changes at generated token923. Actors and the third phase are
skipped as required. Raw replay times25.3935/26.2801s give no improvement and
are unqualified; the exception leaves candidate counter-tail coverage incomplete.
Native2K compile buffers,1K configured cap,14336-token KV reserve, seven slots,
precision and cacheA130 remain verified. This candidate is rejected.

The [retained native attention comparison](preparation/native_attention_q1_q5_retained_CPU_v1.json)
also checks identical last-query operands at31489 context tokens. Native q1/q5
dispatches differ in1263/1414 BF16 words of16384 on5090/4090, respectively;
relative RMS differences are0.113/0.129%. The old segmented q5 result is closer
to native q1 but still differs. This confirms geometry-dependent attention
arithmetic and supplies no model-quality or performance qualification; the
previous segmented full-model rejection remains binding.

The [native2D value-column operation screen](preparation/value_columns_operation_closed_audit_v1.json)
now passes all40cases across two/four output-column parts and both architectures.
Independent read-only CPU loading verifies every saved BF16 word against native
for eager and CUDA graph execution; the original FP64 gates also pass. QK,
causal masks, KV traversal and softmax reductions retain their native code.
Only V/output columns are partitioned, with distinct compiled source/cache keys
and unchanged native JIT objects. Eight CPU tests and installed native host/JIT
checks precede the GPU screens. All raw tensors, failures and source pins stay
retained.
Four parts meet the predeclared1.1× short-operation speed gate in all four
warm/evicted eager/graph modes:1.252–1.269× on5090 and1.199–1.210× on4090.
Registers fall from255 to158/162, shared memory from83200 to58624bytes, and
recorded register spills from34/14 to zero. These changes occur together, so
the speedup is not attributed solely to spills. Two parts remain numerically
qualified but miss that speed gate. This operation currently selects singleton
five-query global attention; paired native decode batches require their own
geometry checks before model integration. No end-to-end MFU or full-quality
promotion follows from this operation result.

The [paired-prefix operation screen](preparation/value_pairs_operation_closed_audit_v1.json)
then passes all16cases across5090/4090, including separate physical KV pages,
mixed context lengths, partial-query fallbacks and output bounds. Every saved
BF16 word matches native and the original FP64 gates pass. The near32K pair
improves1.258–1.274× on5090 and1.117–1.123× on4090. Installed backend CPU
checks confirm16padded rows become10actual queries with unchanged scalar scale
views, and controller regressions require paired installation before actors.

The [closed first model integration](preparation/value_columns_native_closed_audit_v1.json)
passes all8public/repeat,18frozen and6retained-reference comparisons, cacheA130,
native KV/transport and all-six-rank column-kernel witnesses. The kernel stays
fixed throughout;26.5289/24.1668/26.2364s phase times describe GPU/CPU/GPU
feedback transport and do not establish matched kernel on/off performance.
Its [native120s readout](preparation/value_columns_native_compact_readout_v1.json)
is20.1781–34.7184% useful MFU,3558.9prefill and113.6333generation tokens/s,
1826.11W mean board power and219.134kJ integrated six-board energy.
Aggregate DRAM read/write rates are1231.69/104.25GB/s; all same-window power,
DRAM and PCIe coverage checks pass. Twelve tasks are attempted and interrupted,
with none completed/resolved and zero errors. Full quality, native task quality,
useful near32K and600s/all-ten>50% remain unqualified.

A [bounded actual-agent profile](preparation/value_columns_profile_job_v1.json)
is admitted after this short result. It retains the original gates and fixed
kernel, then captures32native iterations after a256iteration delay inside
twelve-agent CPU-feedback inference. NVTX target/assistant heads and proposals
delegate native methods. Actual GPU graph-node/kernel/API joins must establish
M10 coverage and the remaining critical path; profiled timings earn no new MFU
or speed qualification. Four controller tests and installed M10/M2 callback,
failure, balanced-range and worker-inheritance checks pass before admission.

No old numerical threshold is relaxed; full1501/native task quality and600s
qualification remain required. [vLLM's numerical caveats](https://docs.vllm.ai/en/latest/features/speculative_decoding/#lossless-guarantees-of-speculative-decoding)
do not substitute for local quality evidence.

The [32K decode bandwidth scenarios](preparation/decode_bandwidth_scenarios_CPU_v2.json)
use the original small checkpoint header, installed BF16 KV geometry and existing
hardware metadata. They distinguish prefill contention from KV traffic during
long generation. These calculations assume independent requests, nominal
bandwidth, no cross-call cache reuse and idealized weight amortization; they
are not proven hardware limits or measured throughput. Higher concurrency and
multiple accepted tokens per KV scan warrant investigation, but neither is
admitted or quality-qualified by this calculation.
The [installed-code BF16 KV accounting](preparation/KV_capacity_content_accounting_v1.json)
keeps concurrency planning separate from a physical fit claim. For one full32K
request, unpadded full/local steady content is0.6587GiB on each5090 rank,
0.3611/0.3770GiB on4090 ranks2/3 and0.5793GiB on4090 rank4. At24 requests,
that is15.81GiB per5090 and13.90GiB on rank4 before weights, workspaces,
allocator padding and in-flight retention. The installed config's shared
in-flight bound is14336tokens; multiplying its per-request worst cap by request
count would double-count that shared budget. Actual pool/runtime specs and
no-preemption fit remain required. `attention_k_eq_v` duplicates projection
weights, but native K/V normalization differs and RoPE changes K, so that flag
does not establish cache aliasing. No KV layout, precision or concurrency change
has been admitted from this CPU accounting.

The official QAT assistant [configuration](preparation/MTP_QAT_assistant_metadata_CPU_v1.json)
is now retained at commit96d4c8ca3cb38c107a8478587878124895d1e844:
backbone5376, assistant1024, four fully KV-shared decoder layers. The
[CPU head-lookup prototype](preparation/MTP_PP_head_embedding_installed_CPU_v1.json)
fixes the reproduced text-path PP6 embedding-width mismatch, with scaled
embeddings/stub projections identical to the shared-embedding reference and
zero extra embedding-weight storage. It preserves the assistant's own1024-wide
head. This uses128 synthetic vocabulary rows, one projection column and no
decoder layers. The [joint review](preparation/MTP_QAT_PP6_CPU_joint_review_v1.json)
retains the actual-checkpoint head/input-embedding identity and installed source
hashes. QAT pairing, actual head layout, KV donors, multi-rank runtime, model
numerics/quality and speed remain unqualified. No assistant weights were used
in that CPU test and no serving image/source or live workload was changed.
A separate [public immutable assistant snapshot](preparation/MTP_QAT_assistant_download_receipt_v1.json)
has now been downloaded into its own artifact directory:971265641bytes verified
against upstream Git/LFS hashes and read back. All48 model tensors are BF16;
the effective vocabulary/ID map matches the target. Input embedding shape is
262144×1024 and pre-projection1024×10752. This does not qualify QAT precision
pairing, real PP6 initialization, outputs, native task quality or speed.

The [guarded native PP6 embedding-sharing probe](preparation/MTP_bootstrap_admission_decision_v1.json)
was bounded to800s and eight natural512-cap math responses. It would reuse
the last stage's resident native embedding module if the real full-vocabulary,
BF16, contiguous, same-device TP1/PP6 layout matches. It preserves the draft's
own1024-wide output head and allocates no embedding copy. It fails if those
conditions differ. [Six exact-image meta-tensor alias guards](preparation/MTP_native_embedding_guards_CPU_v1.json),
an [installed worker import](preparation/MTP_native_embedding_installed_CPU_v1.json),
eleven controller cases and an [actual CPU launch-boundary check](preparation/MTP_bootstrap_actual_launch_CPU_v1.json)
pass. Proposer/verifier sources are pinned; native bodies are unchanged. The
private process uses the original AsyncScheduler, one draft token and standard
verification, with target local58/full59 KV donors and real post-reset native
calls required. Its [first actual initialization attempt](preparation/MTP_bootstrap_closed_audit_v1.json)
stopped before readiness and completed zero responses. The assistant inherited
the target's PP6 configuration; native model validation rejects its missing
`SupportsPP` interface before the embedding hook is reached. The original exit1,
logs and source snapshots remain retained. Full precision pairing, frozen
long-history/1501/task quality, throughput and MFU remain open.
The [startup root-cause receipt](preparation/MTP_PP6_startup_root_cause_v1.json)
also reproduces the same failure through the installed model/registry validator.
A [full native config-constructor check](preparation/MTP_local_draft_config_installed_CPU_v2.json)
passes with a copied local PP1 assistant config and unchanged target PP6, forced
TRITON_ATTN, target QAT/BF16 and standard verification. It uses CPU device metadata;
no global groups or model tensors are created. Its earlier missing-required-field
setup failure and source are preserved separately. The
[new private initialization proof](preparation/MTP_local_bootstrap_closed_audit_v1.json)
now closes successfully after13targeted guard/runtime/binding cases, installed worker import
and an actual run-callback/Docker check. It additionally requires actual global
PP6 and local draft PP1 witnesses before/after. Native validation remains active;
the assistant is not falsely labelled as implementing SupportsPP. All8public
responses and exact repeated token/text/finish/top5/logprob checks pass, with
actual native proposer/verifier calls after reset, local58/full59 KV sharing,
native embedding alias and the original assistant head. Queue wall time is
178.01seconds. This proves the bounded initialization/public-repeat path;
long-history numerics, full1501 and native agent/task quality, matched speed and
sustained MFU still require their own evidence. No serving configuration is promoted.

A separate [CPU header inventory](preparation/prefill_BF16_shadow_footprint_CPU_v1.json)
estimates54.55GiB of additional matrices for a possible prefill-only BF16 weight
cache, distributed10.91/10.91/7.24/8.13/6.45/10.91GiB over the current six stages.
This is an untested arithmetic/memory/performance proposal. It does not prove
free VRAM, exact equivalence to native Marlin dequantization, or any speedup;
represented-input FP64/native/candidate checks and actual KV headroom must come
before model-level or sustained claims. Original compressed QAT weights remain intact.

**2026-10-18 storage diagnosis:** three retained incidents at06:49:47,08:48:48
and12:47:18IST
show the same Samsung990PRO4TB controller losing communication, failing reset,
then causing EXT4 to abort and mount `/alex` read-only. An external reboot restored
the controller and mount; it did not establish a corrected cause. The goal was
previously blocked during the outage and resumed after recovery and source checks.

The earlier [causal assessment](storage_fault_20261018/ssd_diagnosis/root_cause_assessment_v2.json)
incorporates the user's two administrative read-only reports. A decoded firmware
BERT record contains an unmasked fatal PCIe **Surprise Down** on upstream
`0000:20:03.2`, the affected SSD's port. Its sections have no valid timestamps.
The BMC records203 motherboard3.3V low-voltage assertions, including one38seconds
before the second failure, but none within three minutes of the first failure.
The reported2.94–2.98V is not a calibrated measurement at the SSD connector;
these events do not prove a PSU fault. CPU/DIMM threshold alerts are also retained.
The other SSD remains healthy, and the user confirms no hardware changes.

The affected drive or its individual M.2 path are the primary suspects; exact
firmware, controller electronics, contact and local power causes remain unresolved.
Direct SMART shows2% used,100% spare and zero media/error/thermal counters.
APST and endpoint/upstream ASPM/L1 substates are disabled now. Linux lacks AER
control under firmware-first reporting, so zero Linux counters do not exclude
link faults. Both drives still use4B2QJXD7, preceding Samsung's recognition/read
stability fixes. No firmware, power policy, reset or repair was performed.
After the read-only diagnosis and fresh storage/source/resource checks, one
[bounded heterogeneous screen](preparation/partition_admission_decision_v1.json)
was admitted through the existing FIFO queue while storage was live/writable.
That recovery was temporary. No unrelated owner or hardware setting was changed.

The third incident is now preserved in the
[live-failure assessment](storage_fault_20261018/ssd_diagnosis/root_cause_assessment_v3.json).
The affected port changes from clean post-boot status to a latched fatal Surprise
Down; the healthy SSD port remains clear. Independent raw PCIe reads find the
affected endpoint's BAR address zero while Linux retains its0xb2500000 resource.
At that capture the link was up at16GT/s x4, but NVMe remained dead, capacity
was zero, and `/alex` was read-only. Queue status also returned EIO; new workload
admission was held. No numerical GPU job was admitted for the interrupted
normalization preparation.

The new BMC capture preserves all536previous rows and adds144. Its clock steps
back four hours after SEL249; the current host/BMC comparison confirms this
offset. Correcting only that suffix places a reported2.93V dip roughly25–32seconds
before kernel detection. The installed NVMe I/O timeout is30seconds, making
this timing consistent with a supply/reset disturbance. Sensor calibration,
voltage at the SSD and the initiating component remain unproven. Power/reset
is now the leading trigger hypothesis; a working peer does not exclude a
state-dependent firmware defect. The last cached SMART reading,252seconds
before failure, is58C composite/68C sensor2 with zero media/thermal warnings.
The [retained-evidence audit](storage_fault_20261018/ssd_diagnosis/live_failure_20261018T071718Z/closed_evidence_audit_v1.json)
passes the port-status, BAR, clock-offset and health consistency checks.
No reset, reboot, repair, firmware, clock or power-setting change was performed.

After external hardware work, the affected SSD now reports8B2QJXD7 and the
root SSD retains4B2QJXD7. The
[recovery check](preparation/recovery_8B_source_input_check_v1.json) records a
new boot, writable `/alex`, six matching retained input hashes, unchanged model
configuration/weight metadata and the original image. The separate
[hardware-session record](../e2b_qat_20261017/preparation/nvme_reproduction_v176/README.md)
reports persistent voltage symptoms and thermal-guard interruptions; durable
recovery is not established. The user explicitly authorized reconciling the
terminal old-boot E2B attempt and resuming the shared queue. Its
[reconciliation](preparation/E2B_old_boot_reconciliation_v1.json) preserves
unknown parent exit/time fields and all original partial evidence. No live
worker was terminated or restarted by that reconciliation.

Recovered [V165 telemetry](storage_fault_20261018/ssd_diagnosis/recovered_V165_after_8B_v1/recovered_telemetry_audit_v1.json)
contains5,196 complete board rows followed by the original zero-filled tail.
Last staggered six-board readings total2,041W about35seconds before kernel
detection. The last host sample reports145.77GiB cgroup memory, including
10.38GiB dirty file cache. These are pre-failure observations, not synchronized
failure-instant power, a completed measurement or proof of causation.

The [native normalization screen](preparation/norm_determinism_closed_audit_v1.json)
now closes successfully on GPU5/5090 and GPU2/4090:288 case executions across
two default and two stable cold processes per architecture. Every prospective
FP64/FP32/BF16 interval, scalar-reference and fixed-geometry repeat check passes;
stable batch-first-row and cold-process hashes match. Default cold pairs also
match, so this isolated contiguous fixture does not reproduce the whole-model
variation or cover packed QKV fusion. Two of36 native/stable case outputs differ
on each architecture; numerical qualification does not imply byte identity.

The first independent audit required the separate deterministic flag to stay
true and failed; its source and failure are retained. The
[installed CPU reproduction](preparation/policy_restore_installed_CPU_v2.json)
shows Dynamo restoring the prior global deterministic-algorithms flag, which
also clears that compiler flag. Batch invariance stays enabled. Native codegen
uses their logical OR, and all48 stable generated kernels carry both effective
deterministic and batch-invariant metadata. The corrected audit passes without
changing any GPU result or numerical bound.

After four controller regressions, actual frozen-launch checks and an
[installed observer check](preparation/policy_witness_installed_CPU_v1.json),
two identical-placement private cold engines are
[admitted](preparation/policy_prefix_admission_decision_v1.json) through the
resumed FIFO. Each replays the original21-call sensitive prefix with native
deterministic/batch-invariant Inductor settings, while the separate vLLM batch
invariance feature remains off. The
[closed policy audit](preparation/policy_prefix_closed_audit_v1.json) verifies
actual compiler policy, BF16 dtype and all60 loaded layers on every worker,
generated-kernel policies and complete six-board telemetry. Both engines have
identical21-call token/text/finish outputs and exact within-engine repeats, but
GSM340 fails in every prefix:18/21 replies pass per engine. This covers only
seven unique examples. The policy is rejected for quality; repeatability does
not establish correctness. No full-corpus or sustained successor is promoted.

One [bounded decode trace](preparation/decode_trace_admission_decision_v1.json)
is separately admitted on the previous passing request-isolated scheduler,
original equal-layer placement and default compiler policy. It retains the
54-response frozen comparison and3 excluded warmups, and captures at most32
worker steps after256 delayed steps in the candidate decode phase. These
fixed128 inputs are profiling evidence, not natural-stop functional or near32K
quality qualification. The [closed trace audit](preparation/decode_trace_closed_audit_v1.json)
passes all57 payload/reply checks, frozen comparisons, scheduler/cache/preemption
checks and complete hardware coverage. The job closes in555.76seconds. Large
trace files remain external with hashes; the existing failed policy gates remain
binding and profiled timing is not a new MFU result.

The [trace analysis](preparation/decode_trace_analysis_v1.json) verifies all six
physical UUIDs and32 complete10-layer passes per card over198.10ms. Nsight's
recorded clock offset matches independent host monotonic anchors within726ns.
The30 scheduler records inside that GPU interval and32 within50ms of its
boundaries all contain one decode query, six running requests and seven slots.
NVTX generation numbering is not used to infer batch size. The
[six-stage CSV](decode_trace_stage_costs.csv) retains the kernel measurements:

| Representative physical GPU | Marlin ms/step | Vocabulary GEMV ms/step | Non-NCCL kernel union ms/step |
| --- | ---: | ---: | ---: |
|0 /5090|1.753|0|2.425|
|2 /4090|3.367|0|4.222|
|5 /5090|1.775|1.769|4.560|

NCCL kernels overlap other work and can spin; their durations do not measure
pure transfer cost. Equal layer counts leave4090 projection work and the last
5090's vocabulary head relatively expensive. A prefill-balanced partition need
not balance decode. Conditional logical weight rates in the analysis are not
DRAM measurements; hardware counters remain separate.

A [header-only memory plan](preparation/single5090_memory_plan_v1.json) evaluates
one native singleton replica on a5090 before any new topology experiment. The
checkpoint represents21.667GiB and conservative separate BF16 K/V for one32K
context has3.281GiB of steady-state logical K/V. The observed31.426GiB device capacity leaves only0.192GiB
under the original0.8 budget, or3.335GiB under a proposed0.9 budget, before
runtime/allocator/activation/repacking costs. The native constructor ties the
vocabulary head to embeddings, but actual allocation and fit still require a
bounded GPU check. No speed/quality claim is made by this CPU plan.

One [GPU5 singleton fit canary](preparation/singleton_fit_admission_decision_v1.json)
is now admitted through the shared FIFO after four controller regressions and
an [actual-image CLI check](preparation/singleton_fit_installed_CPU_v4.json).
The separate native CLI launcher declares PP1, one sequence and0.9 memory;
the frozen six-GPU ADK launcher/validation remains unchanged. The CPU parser
uses the native CPU platform only to construct defaults without GPU exposure;
actual loaded GPU/model/precision/alias/runner metadata must pass before any
quality call. The original seven-call prefix runs twice, stopping on the first
loss or changed repeat. Only all14 passes permit one original31489-token prompt.
Its single-board NVML records are diagnostic; no DRAM, full-quality or six-GPU
MFU qualification follows from fit alone. Earlier CPU preparation failures and
every existing failed quality gate remain retained.

The [native KV-spec check](preparation/singleton_native_KV_accounting_CPU_v1.json)
refines the header plan: two in-flight2K batches require6.418GiB in the native
unpadded60-layer specs at block16, since sliding-window allocation retains
in-flight chunks too. Header totals also include2.625GiB of separate head data
and1.072GiB of vision tensors. Neither logical window size nor full checkpoint
bytes alone establish runtime allocation; the original receipt stays unchanged.

The [first singleton attempt](preparation/singleton_fit_closed_audit_v1.json)
loads the native model in18.7GiB and reports6.48GiB KV memory /33,079-token
capacity, but closes with exit1 before any quality call. The read-only observer
incorrectly looked for the head on the outer multimodal wrapper. The
[corrected lookup](preparation/singleton_wrapper_installed_CPU_v1.json) passes
three actual-native-class CPU checks for nested tied/untied/duplicate models.
A [second attempt](preparation/singleton_fit_admission_decision_v2.json) is
admitted with the same serving parameters and fresh private caches. The old
failure/logs/source snapshots are preserved; actual near32K serving and quality
remain unproven until the gated requests complete.

The [second singleton audit](preparation/singleton_fit_closed_audit_v2.json)
now verifies all60 loaded layers, the exactGPU5 UUID, BF16/autoKV, V2/two async
slots and the actual tied head/embedding parameter. The configured32K engine
initializes successfully, but loses original-correct GSM340 at its third
response and stops; the long request is not executed. The candidate is rejected
and no six-GPU or sustained MFU claim follows from memory admission.

The [failure localization](preparation/singleton_failure_localization_CPU_v1.json)
finds exact full-token/text matches for preceding GSM85/408; GSM340 first
diverges after123 common generated tokens and ends at6 instead of the original
correct4. One [complete checksum pass](preparation/checkpoint_official_integrity_CPU_v1.json)
matches all23,265,352,448 weight bytes to Google's official SHA256 at
[release commit ca9d525](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct/commit/ca9d5250d08695be35f2d632b434938b6d4aecfe).
The tokenizer also matches its official checksum, and checkpoint head/embedding
bytes are identical. Current checkpoint corruption is excluded; this does not
identify the operation causing the answer branch change or the separate SSD
link-failure cause.

The [native cast-policy inspection](preparation/native_cast_policy_research_CPU_v1.json)
verifies an installed eager-cast-preservation setting. Its
[scope inventory](preparation/native_cast_policy_scope_CPU_v1.json) includes
fused GELU/product and residual/norm kernels, so unary RMSNorm checks alone
would be insufficient. The [prospective arithmetic contract](preparation/cast_screen_numeric_contract_v1.json)
covers GELU/product, residual/scalar/next norm, embedding/norm, and packed Q/K/V
norm/RoPE for both local and partial full attention. It uses represented BF16
fixtures and learned weights, FP64 intervals and independent scalar checks.
These are derived operation fixtures, not captured QKV inputs or32K model work.

The [first GPU probes](preparation/cast_screen_closed_audit_v1.json) both stop
before any case: Dynamo cannot trace a SimpleNamespace constructed inside the
test wrapper. Their failures and original sources are retained. Moving that
object outside the graph changes no native arithmetic or numerical bound.
The [revised installed CPU check](preparation/cast_screen_installed_CPU_v2.json)
passes20 actual-native cases and full-graph Dynamo tracing with an eager backend;
it does not compile GPU kernels. The [second attempts](preparation/cast_screen_closed_audit_v2.json)
pass the first two default GELU cases/card, then hit the6GiB allocation cap in
the2048-row FP64 reference. The arithmetic bounds and fixture geometry remain
unchanged for a revised12GiB diagnostic cap; all earlier failures are retained.

The [closed third probes](preparation/cast_screen_closed_audit_v3.json) pass all120
cases across GPU5/5090 and GPU2/4090, including240 output checks, independent
scalar references, exact fixed-geometry repeats and actual generated policy
metadata. Maximum reserved memory is6.401GiB. Each mode/card checks381,568,512
output elements. Cast preservation reduces eager differences from about110million
to412 on the5090 and372 on the4090; residual differences remain, so this does
not establish eager bit identity, actual-input QKV coverage or model quality.

The [bounded model follow-up](preparation/cast_prefix_closed_audit_v1.json)
passes all15 replies in186.13seconds including cold startup. Both repetitions
of the seven original sensitive prompts pass unchanged public graders and
match token/text/finish within the engine. GSM340, which the default singleton
lost, is now correct in both repetitions. The original31489-token retrieval
request also passes and matches the original reply exactly. All60 loaded layers,
BF16/autoKV, tied head,32K configuration, actual cast policy before/after and all25
generated fusion-policy entries are verified. This is a small quality screen;
full1501/all1458-original-correct and600s performance remain unqualified.

The [six-GPU transfer audit](preparation/cast_policy_prefix_closed_audit_v1.json)
now passes all21 original replies under1K/2K/1K native caps at the prior
heterogeneous partition12,12,8,9,7,12. Every prefix has identical token/text/finish,
including correct GSM340 and831; all four worker-policy/placement observations
and generated fusion policies pass. Six-board power/DRAM/PCIe coverage is complete.
This extends the small quality screen across PP boundaries, not to full-corpus
quality. The earlier default-policy51.667% timing cannot be attributed to changed
arithmetic; the new matched measurement below measures cast preservation directly.
No full-quality or sustained successor is automatic; earlier failures remain binding.

The [cast-preserving performance recovery](preparation/cast_budget_failure_recovery_v1.json)
independently verifies all three original near32K2K/1K/2K phases, including public
and same-engine token/text/finish/top-five/logprob gates and complete six-board
power/DRAM/PCIe coverage. The1K candidate is **51.581% useful MFU**,1.1284x faster
than the faster2K control and uses4.70% less board energy for equal work.

| Cast-preserving measured work, warmup excluded | 2K before | 1K candidate | 2K after |
| --- | ---: | ---: | ---: |
| Wall seconds |25.947|22.995|26.114|
| Published-reference MFU |45.712%|51.581%|45.421%|
| Prefill tokens/server-prefill second |8,019.59|9,168.99|7,960.48|
| Decode excluding first/server-decode second |26.041|26.078|26.162|
| Mean six-board watts |2,419.00|2,601.25|2,424.70|
| Observed six-board joules |62,766.56|59,815.51|63,317.64|
| Aggregate DRAM read GB/s |1,256.96|1,428.82|1,249.99|
| Aggregate DRAM write GB/s |166.99|167.45|164.82|

[CSV](cast_preserving_near32k_measurements.csv) also retains summed per-card NVML
PCIe RX/TX rates in their reported kB/s units. These short prefill-heavy intervals
do not qualify600s performance or long-generation MFU.

The same engine answers all30 original math/code canary replies correctly, with
exact repeat matches. It then exits1 on an erroneous reporting assertion: all
prompts and actual batches are at most461 tokens, so requiring a full1024-token
batch cannot be satisfied. The [original failure](preparation/cast_budget_closed_audit_v1.json),
stale performance-only window and missing tight quality interval remain intact.
The recovery audit verifies the real broader402.624-second51-call window through
the recorded pre-cleanup boundary, all five recorded snapshots of six workers
and generated fusion flags. This window includes grading; it is not an invented
quality-only interval. The corrected cap guard accepts native short batches and
still rejects over-cap, isolation and slot changes; five CPU regressions pass.
Actual full1K batches were independently verified in the near32K performance phase.

A [CPU-only full-quality partition](preparation/cast_full_quality_partition_CPU_v2.json)
covers all1501 canonical cases and1458 original-correct obligations in17 fixed
contiguous groups, with no duplicated or omitted cases. The previous complete
native global-B1 run took5266.41seconds. The first fixed89-case shard is now
[admitted](preparation/cast_quality_shard00_offset000_v2_job.json), after six
controller regressions and actual1501-case/source/launch checks. Its original
v1 launch stopped before model startup or calls on an asynchronous telemetry-file
creation race; that [failure](preparation/cast_quality_shard00_offset000_closed_audit_v1.json)
is retained. The retry waits for real initial samples and keeps every case intact.
Cold-launch-through-cleanup board telemetry is separate from post-ready counters.
The [closed first segment](preparation/cast_quality_shard00_offset000_closed_audit_v2.json)
independently qualifies80 first responses, preserving all79 originally correct
answers among them. The560-second admission deadline leaves nine of the89
selected cases unrun. Actual six-worker mapping, policies, generated fusion
metadata, zero-cache/preemption, serial native-cap execution, post-ready counters
and whole cold-launch-through-cleanup board coverage all pass. The whole cold
model run takes687.86seconds. No short prompt was padded to fill1K.

[The first continuation](preparation/cast_quality_shard00_offset080_closed_audit_v2.json)
closes the remaining nine original indices80–88 without new losses. Its exact
launch UUID order and six-board model-memory/counter evidence verify placement;
it has no live PID snapshot. The next launcher captures identities automatically.
The [second group segment](preparation/cast_quality_shard01_offset000_closed_audit_v3.json)
then independently qualifies85 more first responses, original indices89–173,
before its prospective560-second admission deadline. Actual six-worker identity,
policies, generated fusion metadata, zero cache/preemption, native serial cap,
post-ready counters and whole cold-model board coverage all pass. Its cold model
run takes705.78seconds. Seven selected cases remain unrun.

[The seven-case continuation](preparation/cast_quality_shard01_offset085_closed_audit_v3.json)
closes successfully with all seven original answers preserved and complete
worker/policy/counter/whole-job coverage. [Coverage](preparation/cast_quality_coverage_after181_v1.json)
is181/1501 with no new original-correct losses;1320 cases remain. A resume guard rejects repeating the
qualified prefix, and six aggregate CPU regressions reject duplicate answers,
mixed configurations and false-green loss records while permitting qualified
deadline fragments. The first original-correct loss stops further evaluation.
Full quality and the600s milestone remain unqualified.

The [installed completion-observer check](preparation/prefill_completion_installed_CPU_v1.json)
pins the actual native engine/scheduler sources. Four CPU regressions verify
in-flight identity, unique uncached prompt positions, native argument/result
forwarding and conservative boundary credit; two controller regressions verify
the fixed interval, predetermined warmup, natural final reply and stop-on-loss.
The observer records time before unchanged native scheduling and at the native
GPU-result completion callback. Only whole steps inside a window earn lower
FLOP credit; crossing steps are excluded from that lower bound. Decode/head and
extra async queries receive no credit in this conservative prefill-only ledger.
The original600s mode required complete quality before launch. The12s
[bounded GPU proof](preparation/completion_observer_closed_audit_v1.json) now
closes in178.60seconds: all418 scheduled model steps match completions and all
ten original natural replies pass public/frozen-repeat gates. The conservative
prefill-only lower bound is50.3207% over the fixed12s interval; six-board power,
DRAM/PCIe and whole cold-model coverage pass. This qualifies observation on the
actual model; it does not qualify sustained timing or the full corpus. Two
[independent-auditor regressions](preparation/completion_observer_independent_audit_CPU_v1.json)
reject missing completions, repeated query positions, false timestamps, foreign
reply IDs and count mismatches.

The [cost decision](preparation/sustained_diagnostic_cost_decision_CPU_v1.json)
measures25.98 generated tokens per quality-wall second; the remaining reference
generation alone is roughly2.5hours before cold starts or prompt/answer drift.
The short51.58% result has only1.58percentage points above50%. After the actual
GPU observer passes, the [provisional600s diagnostic](preparation/cast_sustained_diagnostic_job_v1.json)
therefore tests continuous performance before further expensive quality work.
Its admission binds the exact181-case quality configuration and rejects changed
checkpoints, duplicates, losses or false complete flags. Ten observer/controller/
admission CPU checks and the actual frozen launch pass. The original six near32K
prompts cycle after a predetermined six-response warmup; all ten minute windows,
natural public/frozen replies and same-window six-board counters/power are required.
The diagnostic is admitted through the FIFO and remains provisional. Full1501/
all1458 quality and the final sustained milestone remain incomplete; no arithmetic
tolerance or final success condition is relaxed.

The [closed600s diagnostic](preparation/cast_sustained_diagnostic_closed_audit_v1.json)
passes independently: **51.3092% conservative useful MFU**, with every one-minute
lower bound above50% (minimum50.0844%). Only original uncached prompt matrix work
is credited; output head, decode and boundary-crossing chunks are excluded from
the lower numerator. The tighter full-window prefill-only interval is51.3092–
51.3782%; its upper end does not bound total-model MFU above. All162 natural
replies pass original public and frozen-repeat checks, including six predetermined
warmups. All scheduled model steps, actual worker placement/policy and all eleven
fixed600/minute power/DRAM/PCIe windows pass. No final quality qualification follows
from repeated performance prompts.

| Closed near32K600s diagnostic | Measurement |
| --- | ---: |
| Conservative useful MFU lower bound |51.3092%|
| Minimum minute lower bound |50.0844%|
| Mean six-board power |2631.75W|
| Observed six-board energy |1,579,051.75J|
| Aggregate DRAM read/write |1422.65 /166.89GB/s|
| Aggregate NVML PCIe RX/TX, reported units |7,254,165.67 /1,444,771.43kB/s|
| Prefill/server-prefill second |9105.33tokens/s|
| Decode queries excluding first/server-decode second |25.9521tokens/s|
| Whole cold-model time /board energy |752.95s /1,688,016.06J|

The phase rates cover156 admitted measured responses, excluding warmups and
including the natural final reply spanning the fixed end. MFU/counters/power use
the exact fixed600s interval. The denominator remains1124.1TFLOP/s. Original
31489-token prompts remain distinct from full32768 occupancy, nativeSWE and
long-generation workloads. [Minute CSV](cast_sustained_diagnostic_v1_minutes.csv),
[standalone figure](cast_sustained_diagnostic_v1_minutes.png) and
[figure provenance](cast_sustained_diagnostic_v1_figure_provenance.json) preserve
the closed evidence and all ten windows.

Full quality remains181/1501 with1320 untested cases. The
[next89-case group](preparation/cast_quality_shard02_offset000_v4_job.json)
is admitted through FIFO with the same arithmetic, canonical prompts/groups,
natural caps and first-response obligations. Its bounded admission deadline is
980s and this process's actual collectors last1100s, within a1300s whole-job
bound. This avoids the extra cold restarts needed by both earlier groups'560s
deadlines. Eight controller and two collector regressions pass; the collector
factory is restored even on failure and shared observer source remains intact.
Actual collector commands and coverage must pass the independent audit. No
unfinished case or quality condition is waived.

The [89-case closed group](preparation/cast_quality_shard02_offset000_closed_audit_v4.json)
now passes without a restart: all original first responses and six-worker,
policy, generated-code, zero-cache/preemption, actual1100s collector commands,
post-ready counters and whole cold-model power coverage pass. [Coverage](preparation/cast_quality_coverage_after270_v1.json)
is270/1501 with no new losses;1231 cases remain.

A [finite local coordinator](preparation/continue_cast_quality.py) is started
under the [bounded remaining-corpus decision](preparation/quality_finite_coordination_decision_v1.json).
Eight [CPU checks](preparation/quality_finite_coordination_CPU_v1.json) cover exact
prefixes, existing pending handles, shared pauses, actual live/fresh dispatcher
identity and stop-before-successor after failed audit. It admits one1300s FIFO
job at a time, using the same980s/1100s timing, and audits every terminal receipt
before choosing the next fixed canonical suffix. It never retries failed first
responses or changes hardware/settings. Source/partition changes, losses,
unqualified evidence or storage/dispatcher trouble stop it for primary review.
The controller is CPU-only, bounded to8h admission time,4GiB address space and
1800CPU seconds; queue workers retain their separately bounded resources. A
cohort-wide process lock prevents duplicate coordinators. Runtime state/events
and source snapshots stay under
`/alex/gemma_swe_artifacts/31b_mfu50_20261018/quality_finite_v1/` with no external
notifications. The [next fixed group](preparation/cast_quality_shard03_offset000_v5_job.json)
is admitted. Complete quality and final goal qualification remain unproven.

The coordinator's first [90-case group](preparation/cast_quality_shard03_offset000_closed_audit_v5.json)
now closes successfully: original indices270–359, including the formerly
sensitive GSM340, preserve all originally correct answers. Actual worker/policy,
generated-code, whole cold-model energy and complete1100s-bounded counter coverage
pass. [Retained coverage](preparation/cast_quality_coverage_after360_v1.json) is
360/1501 with1141 cases remaining; the next fixed group is admitted. No case is
rerun or selected from repeated attempts. The51.31% result is explicitly the
prefill-heavy near32K/natural-short-reply cohort; native agent/long-reply
performance remains unqualified and workload scope has been asked separately
while the original quality sweep continues.

The [output-mix calculation](preparation/output_length_and_KV_sensitivity_CPU_v1.json)
holds measured phase rates constant: a512-token reply at the same31489-token
prompt would yield about8.70% phase-only MFU. This is an analytical sensitivity,
not a measured long-reply result. Its BF16-KV model assumes one HBM read per
represented cache value and omits reuse/compression and other work, so it is
not a universal hardware-limit proof. A short-reply milestone cannot qualify
a different output mix.

The [primary-source MTP review](preparation/long_reply_MTP_primary_review_CPU_v1.json)
records [vLLM's native Gemma4 MTP route](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/)
and the [official target card's QAT assistant precision requirement](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct).
No MTP GPU experiment or weight download is admitted. A
[CPU installed-method witness](preparation/MTP_PP_embedding_shape_installed_CPU_v1.json)
uses the [public non-QAT31B assistant dimensions](https://huggingface.co/google/gemma-4-31B-it-assistant/raw/main/config.json):
1024 draft width and5376 target width. In the tested text path without supplied
embeddings, PP1 shares the target embedding and passes the10752-wide projection;
PP6 skips sharing and produces6400 inputs. Decoder layers and real weights are
omitted; this is a conditional dimension witness, not full initialization or
proof about a compatible QAT pair. Target KV donors, embedding supply, actual
V2 lifecycle, numerical/quality equivalence and useful speed still require
prospective qualification before such a candidate could replace this recipe.

The next [86-case group](preparation/cast_quality_shard04_offset000_closed_audit_v5.json)
also closes with full independent worker/policy/generated-code/work/counter/
whole-energy qualification and no original-correct loss. [Coverage](preparation/cast_quality_coverage_after446_v1.json)
is446/1501;1055 original cases remain. The live finite coordinator admits the
next exact fixed group, preserving the current candidate and every first response.

The earlier default-policy near32K candidate interval measures **51.667% published-reference MFU**
over22.956seconds, with complete six-GPU power/DRAM/PCIe coverage and all original
same-engine output gates passing. This is a short result, not the requested
full-quality/sustained milestone. The whole three-phase energy gate remains
failed because the last control lacks about0.28seconds of power samples.
The same-phase clock-capacity sensitivity is44.713%, not a measured physical
compute ceiling. The [quality-only followup](preparation/budget_canary_spec_v1.json)
**failed** at its seventh response: original-correct GSM8K831 became incorrect.
The [independent failed-prefix regrade](preparation/budget_canary_failure_recovery_v1.json)
confirms six passes followed by this loss. Every prompt and actual scheduled
batch is below1K (maximum149tokens), so the smaller budget did not split them.
The configuration cannot be promoted. Full1501 and600-second gates remain open.

After that public failure, the controller also raised an inappropriate assertion
requiring a full1K batch from these short prompts. Its original exit1, seven
responses and missing summary remain preserved; the offline regrade does not
invent a work interval or recover a power/MFU claim. Two
[bounded matched diagnostics](preparation/partition_quality_admission_decision_v1.json)
repeat only original case831 with2K/1K/2K/1K caps, once per fresh original versus
heterogeneous layer placement. Placement is fixed at native engine startup.
These causal observations do not relax or replace the failed quality gate.
Both [closed standalone controls](preparation/partition_quality_closed_audit_v1.json)
pass all four responses per placement with identical within-engine outputs and
complete hardware/power coverage. The public loss did not reproduce in isolation;
these tests omit the preceding six calls. Its precise cause remains unresolved.
The actual original case831 prompt is117tokens;149 in the admission prose was
the maximum across the earlier seven inputs. The raw original prompts are intact.

A separate [original-placement512-token screen](preparation/prefill512_admission_decision_v1.json)
has closed through the FIFO queue. It keeps all layers on their original GPUs
and compares2K/512/2K in one engine using the original useful near32K prompts,
natural stopping and every frozen/public output gate. Four CPU checks and the
installed native/frozen launch checks pass. Its
[independent closure](preparation/prefill512_closed_audit_v1.json) records
**48.397%** MFU over24.507seconds versus41.558% over28.541seconds for the first2K
control. All14 public answers are correct, but the frozen token/text/top5/logprob
gate fails; retrieval14/17 change generated sequences. The controller stops
before the final2K control. This is not itself evidence of a functional quality
regression, and the original frozen gate remains binding. All observed phase
hardware/energy coverage passes, including actual post-end power samples.
[Rates and energy](near32k_original512_measurements.csv) and
[denominators](near32k_original512_measurements_metadata.json) are retained.
There is no full-quality or sustained qualification, and this result does not
supersede the heterogeneous failure. The original sustained native actor
baseline remains the only fully qualified performance configuration.

The [full-prefix replay](preparation/prefix_replay_closed_audit_v1.json) now
separates within-engine repeatability from startup variation. With identical
first seven payloads, the fresh heterogeneous engine passes all21responses in
1K/2K/1K order. The original-placement engine instead loses originally correct
GSM340 in all three repeats. Both engines repeat their own outputs exactly;
all batches remain below1K and all hardware/energy coverage passes. Neither
cap binding nor a deterministic seven-call history explains the earlier831loss.
The historical qualified baseline and every failed attempt remain intact.

[Compiler-cache inspection](preparation/compiler_tuning_variation_CPU_v1.json)
finds21actual launch differences, including20reduction layouts, between the
failed and passing heterogeneous engines despite136byte-identical common Python
sources. Different summation orders are a concrete hypothesis for the answer
variation. The [cache-controlled trials](preparation/cache_replay_closed_audit_v1.json)
both reject startup before HTTP because native tuning changes selected reduction
settings even after copying the closed caches. They cannot establish causality
or clear a quality gate. Native PyTorch2.13 provides deterministic reduction
controls; the [CPU check](preparation/deterministic_native_CPU_v2.json) verifies
the installed flag and candidate-filter behavior, without claiming GPU numerics.
Operation-level numerical checks and original-corpus quality remain required.

The [installed synthetic CPU preflight](preparation/norm_synthetic_installed_CPU_v1.json)
passes30weighted/unweighted cases at widths256/512/5376 using the exact native
vLLM RMSNorm source and original BF16 checkpoint norm weights. The prospective
forward intervals contain every native result, independent `math.fsum` scalar
checks pass, and deliberately corrupted outputs are rejected. Stress-input range
checks also pass. The bounded check uses one CPU,1GiB and no GPU/model startup;
its transient files are private tmpfs and only this receipt is retained on root.
After storage recovery, the retained activation hash is verified and the
[installed retained-fixture CPU check](preparation/norm_determinism_installed_CPU_v1.json)
passes all six weighted/unweighted width cases. Compiled GPU arithmetic,
cold-process/batch invariance, model quality and performance remain unchecked.
The two one-GPU screens are
[admitted through the resumed shared FIFO](preparation/norm_determinism_admission_decision_v1.json),
on GPU5/SM120 and GPU2/SM89 with2CPU/8GiB/900s bounds each. They retain existing
workload priority; no full-model or sustained-performance successor is admitted.

For decode, [retained scheduler counts](preparation/empty_dispatch_first_principles_CPU_v1.json)
show82.4%empty native serial iterations, usually five between generated tokens,
versus12.5%under request isolation. The native PP feedback queue advances on
these empty dispatches; they cannot simply be deleted. A bounded CUDA/Nsight
trace controller has three CPU checks and an actual CPU-only launcher check;
no new GPU trace or removable-time claim is established yet.

For the original18-history cohort, the [independently audited short screen](preparation/request_pipeline_closed_audit_v2.json)
passes all54 measured responses, with three additional warmups retained and a conservative
**1.647x aggregate throughput gain** and25.064% short-window MFU. This is an
instrumented fixed-work cohort, distinct from the600-second actor baseline.
The26-response natural-stopping canary is independently closed and passed with
zero correct-case losses and exact repeats, including both newlycorrect GSM340
responses. Full1,501-case qualification and a
real600-second actor measurement remain outstanding.

| Same18-history work, warmup excluded | Native after | Request-isolated6 |
| --- | ---: | ---: |
| Wall seconds |137.529|83.499|
| Useful BF16-reference MFU |15.217%|25.064%|
| Uncached prefill tokens per full wall second |2,508.16|4,131.10|
| Output tokens per full wall second |16.753|27.593|
| Six-board mean power |1,610.24W|1,962.77W|
| Observed board energy |221,279.95J|163,890.18J|
| Aggregate DRAM read |820.48GB/s|1,308.22GB/s|
| Aggregate DRAM write |86.81GB/s|105.75GB/s|

Both native brackets pass the frozen repeatability gate. Candidate outputs match
all18 native token/text/finish sequences, top-five sets and0.0005 logprob limits,
with zero cached tokens and preemptions. HTTP peaks are1/6/1;2,597 nonempty
candidate model batches each contain exactly one request. All six hardware
counter coverage checks pass; board-power coverage is at least99.84%.

Mean board power rises while energy for the same completed work falls by about25%.
Individual-request latency also rises under concurrency. The separate server
histogram ratios, including each phase's warmup, show decode queries per summed
request-decode second dropping from25.68 to7.48; this is not aggregate throughput.
[Measurement CSV](short_screen_measurements.csv), [per-GPU CSV](short_screen_per_gpu.csv)
and [denominator metadata](short_screen_measurements_metadata.json) retain both
views. A final uninstrumented/600-second actor comparison must establish how this
short gain transfers to real tool work before adoption.

## Quality-qualified starting point

The [closed original-policy baseline](../adk_inference_20m_20261016/qualified_32k_measurements.csv)
uses TP1/PP6, seed42, APC off,2048 prefill chunks, six maximum sequences,0.8 memory
and one global request in flight. Its independent1,501-case audit loses none of
the original correct cases; future candidates must preserve all1,458 correct
cases in the qualified B1 reference. Earlier concurrency/TP quality failures
remain rejected. A short frozen-output screen does not replace full qualification.

| Measured item | Qualified baseline |
| --- | ---: |
| Useful BF16-reference MFU, including in-flight bounds |7.4605–7.7021%|
| Uncached prefill tokens per server-prefill second |7,019.54|
| Generated tokens excluding first per server-decode second |48.265|
| Generated tokens per whole wall second |34.287|
| Six-board mean power |1,442.57W|
| Observed board power integral |865,541.75J|
| Actual prompt range |1,986–25,098 tokens|
| Per-GPU DRAM read bandwidth |146.85–256.96GB/s|
| Per-GPU DRAM write bandwidth |12.89–15.95GB/s|

The original [per-GPU table](../adk_inference_20m_20261016/qualified_32k_per_gpu.csv)
also retains PCIe hardware percentages and independent NVML KB/s. The configured
32K ceiling is not proof of full32K occupancy.

## First-principles result

[Reconstruction](preparation/qualified_baseline_first_principles_v1.json) reuses
the49 wholly completed calls and their exact causal/sliding attention ledger.
Prefill accounts for97.018% of useful matrix work. The completed prefill phase
reaches41.431% reference MFU; completed decode reaches0.3139%. These are nested
phase rates, not whole-window MFU or physical INT4 utilization.

At fixed completed work,50% requires less than89.526seconds instead of600,
or more than6.702x speedup. Holding every other measured span fixed, removing all
completed-request decode time yields25.610% MFU; removing all non-provider time
yields8.174%. These are conditional Amdahl calculations, not hardware limits.
Both useful-work overlap and phase throughput need improvement.

## Bounded qualified-policy profile

The older [31B trace specification](../../../training_perf/research/inference_adk_31b_profile_screen_20261016_v1.json)
explicitly uses TP2/PP3. It cannot establish kernel attribution for the qualified
TP1/PP6 baseline. The new queued diagnostic binds the actual PP6/B1 policy and
independently audited history outputs:

- Two original4K/26K histories before/profile/after, plus one warmup: seven
  responses,128 fixed generated tokens and top-five logprobs each.
- At most25 traced engine iterations per profiled request on every rank. Disable CPU
  stacks, tensor-shape and memory recording. Profile/export time is diagnostic.
- Preserve exact tokens/text/finish/top-five sets,0.0005 common-logprob tolerance,
  zero prefix-cache work and zero preemptions. Compare to the qualified reference.
- Capture hardware counters and board energy; keep the before/after timing
  phases distinct from the instrumented phase. Neither replaces the600s actor run.
- Reserve physical GPUs0–5 through the existing queue; excludeGPU6 and preserve
  existing workers. Bound the job to900seconds including cold compilation.

The first run closed after216.1seconds with a native Kineto memory-corruption
failure on profiler restart. Six nonempty rank traces for the first history and
three empty restart fragments remain retained. Four responses have unchanged
generated tokens/text against the older reference but fail its top-five/logprob
gate, including unprofiled responses. This does not isolate the cause of the
cross-engine drift. The run remains failed and does not qualify a speed or
quality result; no second profile startup is needed to use its partial attribution.
The [independent audit](preparation/qualified_pp6_profile_closed_audit_v2.json)
separates non-NCCL activity from NCCL-only spans and preserves every fragment.

All2,173 files of the old optional compiler seed are absent. The original seed
manifest and failed preparation remain retained. Version2 uses a new private cold
cache without changing the qualified model/serving settings. CPU validation
checks the actual frozen normalizer, Docker UUID mask and installed vLLM0.30
profiler schema. Nineteen existing CPU regressions and seven new controller
regressions passed before admission.

The next [request-isolated screen](preparation/request_pipeline_spec_v1.json)
uses fresh native/candidate/native controls inside one unprofiled engine. A
source-hashed native scheduler changes only its two admission-loop predicates
to schedule at most one request per model batch, then rotates running requests.
All native allocation, KV ownership, preemption, sampling placeholders and result
dependencies remain in place. Six independent requests can occupy separate PP
batches. Every scheduled batch is witnessed. No arithmetic kernel changes.
Three native-source/fairness CPU tests and five controller/failure tests pass;
the actual installed image compiles the guarded native function on CPU. This
is queued as a bounded diagnostic and must pass every original same-engine
token/text/finish/top-five/logprob/cache/preemption gate before a speed ratio
is qualified. Full functional and600-second quality/performance gates remain.

Its first startup was rejected before any response by an incorrect experimental
Model Runner V1 guard. The original full-quality log and new profile both use
**Model Runner V2**; the V1 engine API name does not imply a V1 model runner.
The [separate retry](preparation/request_pipeline_spec_v2.json) preserves V2 and
seven concurrent queue entries: six forward slots plus one result slot. Eleven
CPU cases and an actual installed-image function/property check pass. The failed
startup and its source snapshot remain intact; no model-result inference is made.
The V2 retry has now closed with the passing1.647x screen reported above.

The [conditional weight roofline](preparation/weight_roofline_v1.json) uses actual
BF16/group32 scale metadata:0.5625bytes per int4 projection weight, or3.556useful
FLOPs per loaded weight byte at B1. Even perfect published DRAM throughput gives
only3.04%/2.17% projection reference MFU at B1 on5090/4090. Ideal weight reuse
needs at least17/24 rows respectively to reach50% for projections alone, before
KV traffic, communication and other costs. This is a conditional traffic model,
not measured saturation or a full-model bound. Request isolation addresses
pipeline bubbles; further quality-preserving weight reuse is still required.

The [closed natural canary](preparation/request_pipeline_natural_canary_closed_audit_v1.json)
adds original natural512/1024-token caps for the six-companion GSM and HumanEval
groups and the native-newlycorrect GSM340 (original zero-based dataset index),
twice. It stops after the first failed or unstable batch. Seven CPU canary/launcher
tests pass; three additional CPU successor tests enforce a finite wait and no
GPU followup or full-quality claim. The successor wrote
`preparation/request_pipeline_natural_canary_closed_audit_v1.json`,
independently regrades changed responses, verifies archived sources and retains
partial/failure evidence. It admits no full-quality or performance successor.

The primary agent separately admitted one [larger-prefill experiment](preparation/request_pipeline_spec_v3.json)
after that audit passed. All phases use an actual8192-token-capacity engine;
serial native controls schedule2048 tokens and the request-isolated six-request
candidate schedules8192. Original model/precision/context/caps and every frozen
quality/cache/preemption gate remain. The controller must witness actual useful
8192-token execution. Three CPU launch-boundary tests and the actual installed
function check pass; four CPU readout tests reject capacity-only evidence or an
incorrect control budget. The GPU job and finite CPU audit are closed. The
[independent audit](preparation/request_pipeline_closed_audit_v3.json) passes all54
responses plus three warmups, zero preemptions and36 actual8192-token batches.
Candidate wall time is91.527seconds versus137.620/137.308 native brackets, a1.500x
gain and22.866% short-window MFU. This is slower than the earlier83.499-second2K
candidate and does not replace it. This combined-policy comparison does not
isolate the marginal8K effect across engines. Full-corpus and sustained gates remain.

Run the controller regression with the CPU pytest environment documented in
[inference_README.md](../../../training_perf/inference_README.md), selecting
`test_inference_adk_31b_pp6_profile.py`. The independent trace-union regression is
`test_inference_adk_31b_pp6_profile_audit.py`.

## Native batch arithmetic diagnostic

A CPU-only buffered file-I/O measurement on CPU30 completed before the storage
fault: three2000-callback repeats cost20.88–21.52microseconds per original
file-mode callback versus0.19–0.22 for a shared-map scalar. At14,795callbacks
this is about0.31seconds of direct CPU work, insufficient by itself to explain
the54-second phase gain. This microbenchmark does not establish engine causality.
The [original result](cpu_io_probe_v1/result.json) and its source are now retained
after post-reboot recovery; runtime caches remain on the artifact disk.

The [native-only batch diagnostic](preparation/projection_batch_gpu5_spec_v1.json)
was admitted through the queue before the disk failure. Six CPU controller regressions, three independent CPU audit regressions and
an installed-image import check passed. It reuses six hash-verified retained
31B M1 BF16 activation captures and original signedINT4/group32/BF16-scale
weights with native Marlin FP32 reduction. Identical inputs at batches
1,2,6,16,24,32,64,2048,8192 isolate batch geometry from changed activations.
Every output is checked for geometry/intrabatch drift and fixed-geometry repeats;
a represented-weight CPUFP64 reference is independently checked with scalar sums.
The bound is one leased GPU5,4CPU,12GiB host RAM,8GiB GPU RAM and600seconds.

The old layer35 native outlier fails the0.1 normalized maximum-error gate; that
failure remains binding and no tolerance is relaxed. This diagnostic qualifies
no backend, full-model quality, real32K occupancy or sustained MFU. It seeks the
source of batch drift before increasing useful weight reuse. No operation result
is established, and admission must be reconciled with the recovered queue.

The [SM120 operation diagnostic](preparation/projection_batch_gpu5_closed_audit_v1.json)
has now closed in30.46seconds with54 cases and stable fixed-geometry repeats.
All six retained down/O projection inputs produce bit-identical outputs for
repeated-input batches1,2,6,16,24,32,64. At2048/8192rows, every sampled matrix
shows first-row and intra-batch differences. The old layer35 native outlier gate
still fails; no tolerance is changed. These six projections and identical
repeated activations do not establish whole-model or heterogeneous-batch
invariance. A same-source SM89/GPU2 diagnostic is now queued, not automatically
promoted from the5090 result.

Some operation rates exceed the fixed published209.5TFLOP/s reference. That
reference is specified at2407MHz, while GPU5 reports a3135MHz maximum SM clock.
Operation-time clocks were not sampled, so boost is a plausible unverified
explanation. These rates are dense-equivalent operation diagnostics and cannot
be called physical utilization or the requested sustained50% MFU. The
[decision](preparation/projection_batch_gpu5_decision_v1.json) also preserves an
initial root-owned tensor read-permission audit failure and its metadata-only fix.

The [original near32K screen](preparation/long_context_spec_v1.json) is CPU-validated
and queued: native/isolated6/native with one excluded warmup plus six measured
original retrieval requests in each phase. All21responses must preserve original
B1 token/text/natural-stop outputs;18 measured replies must pass same-engine
top-five/logprob gates. All original cache/preemption/singleton/seven-slot/precision
requirements remain. Three controller CPU tests cover eight explicit failure
modes; three independent auditor tests and three finite CPU-successor tests pass.
The CPU-only successor audits and retains closed/failed evidence, admits no
GPU successor and cannot qualify full1501 or sustained600s performance.

The [SM89 diagnostic](preparation/projection_batch_gpu2_closed_audit_v1.json)
also closed successfully:54 cases in24.99seconds. For all six repeated-input
projections, batches1/2/6/16 match M1 exactly, while24/32/64 show changes. This
differs from SM120, where the first tested change is2048. Both retain the same
failed historical layer35 outlier gate. Architecture-dependent M1 differences
against the old mixed-GPU captures are also retained; neither run proves model
quality or invariance on every projection/heterogeneous input.

The [closed clock sensitivity](preparation/short_screen_clock_sensitivity_v1.json)
uses the existing5Hz board samples. Scaling each GPU's reference capacity to its
maximum sampled SM clock changes the earlier isolated6 result from25.064% to
21.712%. This is a secondary capacity sensitivity, not a new measured peak or
a changed objective. Idle/downclock samples never shrink its denominator.

The first original near32K screen closed after182.40seconds with a failed
serial-native old-output gate: retrieval15 produced10tokens versus11 in the
older B1 cache. The candidate never ran. Its independent audit retained the
failure, and [original public grading](preparation/long_context_native_control_failure_grading_v1.json)
passes all five observed native replies. Exact old-output failure remains failed.

A [separate v2 cohort](preparation/long_context_spec_v2.json) has closed. It
uses the existing original public retrieval grader for cross-engine quality;
every original case must remain correct and naturally stop under the same128
cap. Candidate and native-repeat outputs must still exactly match the fresh
same-engine native tokens/text/finish/top-five sets and5e-4 logprob gate. Actual
generated-token counts determine work and all output/decode rates. Original
prompts, labels, weights, precision, scheduler and serving settings are unchanged.
The failed v1 is not promoted or rewritten. Three controller tests cover nine
failure modes and accepted correct native variation; four independent-auditor
tests include a replay of controller artifacts and rejection of an incorrect
work numerator; three finite CPU-successor tests pass. The initial replay test
exposed a timing-sensitive CPU concurrency fixture; the replay now synchronizes
its six simulated calls with a barrier, without editing pinned model sources.

All21 original responses passed public grading. All18 measured responses passed
same-engine token/text/finish/top-five/logprob comparisons with zero logprob
difference, cached tokens or preemptions. After completing the work, the controller
failed reporting because its summary omitted `budget_exhausted`. The original
exit1 and incomplete collector closure remain recorded. The field is fixed for
future separately pinned jobs; a CPU regression checks actual shared-observer
teardown. No GPU rerun was needed to recover the already complete phase data.

The independent [workload recovery](preparation/long_context_workload_recovery_v2.json)
verifies every request, grade, paired output, actual generated-work numerator,
interval and six-GPU hardware/power coverage. Native brackets took28.515/28.694s
at41.596/41.336% reference MFU; isolated6 took29.512s at40.190%, about3.5% slower.
Native-before prefill/full-wall throughput was6,625.87tokens/s and output/full-wall
throughput2.280tokens/s, with2,324.68W mean board power and66,287.37J observed
board energy. The candidate is rejected as a new best. Workload recovery does
not change the failed runtime receipt or qualify full quality/sustained50%.

## Original near-32K work and heterogeneous stages

The [CPU reconstruction](preparation/original_long_context_and_partition_v1.json)
verifies six existing retrieval cases12–17 against the original frozen request
file and qualified B1 outputs/grades. Each has31,489 useful prompt tokens
(96.10% of32,768) and11 naturally stopped output tokens. No request is extended,
padded or substituted. This is the original retrieval cohort, distinct from
SWE actor histories and from literal full32,768-token occupancy. The original
answers passed; the new request-isolated screen also passed functional quality
but failed to improve speed, as recorded above.

The exact six-response work is13,332,928,985,038,848 useful FLOPs. At the same
1,124.1TFLOP/s reference peak, strict50% requires this work to finish in less
than23.722seconds: more than7,964.52 uncached prefill tokens/full-wall second.
The corresponding output rate is only2.782tokens/full-wall second, illustrating
why a prefill-heavy MFU result cannot establish high long-generation speed.
Any sustained measurement must retain both phase and full-wall denominators,
natural stopping, real cache/preemption counters, and unchanged workload mix.

The retained partial native PP6 trace shows non-NCCL compute spans of214–230ms
on5090 stages and305–319ms on4090 stages for the same six model steps. A
conditional linear per-layer model selects12/12/8/8/8/12 layers, including fixed
last-stage head work, with a1.161x modeled bottleneck improvement. This is not
a measured gain or hardware bound: full/sliding layer mix, memory/KV admission,
communication and architecture-dependent arithmetic need new evidence. The
trace itself failed its earlier cross-engine logprob/profiler gate. No GPU job
is admitted from this analysis. The independent CPU audit checks useful FLOPs
with an explicit integer causal/window sum and checks the partition recurrence
against exhaustive small-case enumeration.

The [new conditional stage model](preparation/heterogeneous_pp_plan_v2.json)
uses the closed near32K native counters and5Hz NVML clocks. It fits full/sliding
layer costs separately on each GPU class and selects12/12/8/9/7/12 contiguous
layers, placing more work on the5090s. The modeled bottleneck gain is1.240x;
active-SM occupancy is not latency and this is no measured gain. Checkpoint
tensor bytes and logical six-request BF16 KV footprints are recorded, excluding
runtime/allocator/Marlin duplication/workspace. Actual memory admission,
architecture-dependent output changes, communication and whole-job gains remain
unverified by that CPU model. No partial or prefill-heavy
result replaces full quality qualification or the sustained useful32K target.
The subsequent [CPU launch validation](preparation/partition_CPU_v1.json) passes
six tests covering original natural work, eight protocol failures, three loaded
placement failures, plan integrity, a read-only worker observer and actual
shared-observer teardown. The installed image's partition function and actual
frozen normalization/Docker command were checked on CPU. Three independent audit
tests replay controller files and reject incorrect work/rates, missing replies,
unexecuted layers and lost public correctness.

The [separate native partition screen](preparation/partition_spec_v1.json)
closed with exit0 in223.42seconds under its900-second bound, exclusive GPUs0–5,
22CPU and195GiB host RAM. Its
two serial phases each use one excluded warmup plus six original natural-stop
near32K requests. Exact same-engine repeat gates, cache/preemption checks and
actual loaded60-layer witnesses apply. Performance comparisons to the retained
equal10-layer native control will be provisional across engines. Full1501/no-loss
and sustained600s remain open; no automatic GPU successor is admitted. The
[prospective quality canary](preparation/partition_quality_obligations_CPU_v1.json)
verifies15 original B1 correct examples, twice, including GSM85/408/340.
The [independent partition audit](preparation/partition_closed_audit_v1.json)
passes all14 public replies,12 measured same-engine repeats, actual loaded60-layer
placement and complete hardware/energy coverage. The initial auditor incorrectly
required exit0 from intentionally SIGINT-stopped collectors. That failure/source
is retained; a fourth CPU regression accepts exit130 only with completed exports
and rejects a kill or missing export. Runtime observations were not rerun.

The partition's two measured phases reached45.987/45.823% reference MFU and took
25.792/25.884seconds. Conservative useful throughput is1.102x the earlier equal
layer controls across separate engines. Mean board power was2,395/2,430W and
observed energy61,783/62,882J. The
[measurement table](near32k_partition_measurements.csv) retains full-wall rates,
energy and bandwidth; its metadata preserves the cross-engine limitation.
[Stage activity](preparation/partition_stage_activity_v1.json) becomes more even,
but those counters include wait/spin kernels and do not prove compute latency.

The [same-engine prefill-budget experiment](preparation/prefill_budget_spec_v1.json)
then compared native2048/1024/2048 scheduling caps within the unchanged2K-capacity
engine and same partition. Ten CPU tests cover scheduler state restoration,
unsupported modes, original/frozen quality, actual1K work, measured-only server
rates and independent audit replay. It closed with exit0 in246.28seconds.
All21 public replies pass;18 measured replies have identical token/text/finish,
top-five sets and logprobs (maximum difference0). Each phase contains220,491
useful queries including warmup; seven additional scheduled queries receive no
useful-FLOP credit. All actual1K/2K batch,60-layer and seven-slot witnesses pass.

| Original near32K work, warmup excluded | 2K before | 1K candidate | 2K after |
| --- | ---: | ---: | ---: |
| Wall seconds |25.881|22.956|26.021|
| Published-reference MFU |45.829%|51.667%|45.581%|
| Uncached prefill tokens/full-wall second |7,300.20|8,230.23|7,260.77|
| Prefill tokens/server-prefill second |8,027.26|9,175.20|7,983.23|
| Decode queries excluding first/server-decode second |26.094|25.914|25.988|
| Mean six-board power |2,409.53W|2,602.67W|coverage failed|
| Observed six-board energy |62,360.12J|59,747.15J|coverage failed|
| Aggregate DRAM read |1,247.03GB/s|1,420.78GB/s|1,240.81GB/s|
| Aggregate DRAM write |194.24GB/s|198.33GB/s|192.33GB/s|

The [independent budget audit](preparation/prefill_budget_closed_audit_v1.json)
verifies quality, timing, actual useful work and all bandwidth intervals. Candidate
and first-control power coverage are100%; final-control minimum power coverage
is98.929%, below99.5%. Its full three-phase `short_screen_passed` therefore remains
**false**. Candidate timing/energy are complete; the measured gain is1.127x versus
the faster2K bracket. [CSV](near32k_prefill_budget_measurements.csv) omits incomplete
control power/energy values. The
[followup decision](preparation/budget_canary_admission_decision_v1.json) records
the candidate's44.713% boost-clock sensitivity and preserves every failed gate.

The quality-only30-response canary is separately admitted after three controller
CPU tests, three independent regrading tests and three power-tail tests. It uses
original natural512/1024 caps, serial native1K batches, and host-side unchanged
public graders. It stops on the first original correct-case loss or unstable
repeat. New work intervals wait for actual samples beyond their end on all six
boards; no missing power tail is extrapolated. No full-corpus or sustained
successor is admitted automatically.

## Research tied to this bottleneck

- [vLLM0.30 optimization guide](https://docs.vllm.ai/en/v0.30.0/configuration/optimization/):
  prefill chunk size trades latency against throughput. Native chunked prefill
  mixes decode and prefill; a larger budget is a hypothesis requiring measured
  matched work and unchanged quality here.
- [Upstream PP scheduling RFC](https://github.com/vllm-project/vllm/issues/50853):
  greedy admission can fill one batch while leaving pipeline batches empty.
  The actual V2 runner exposes seven queue entries for PP6, including feedback.
  Request-isolated batches retain B1 arithmetic while overlapping independent
  requests in the passing short screen above; full qualification remains open.
- [vLLM batch invariance](https://docs.vllm.ai/en/v0.30.0/features/batch_invariance/)
  describes a beta deterministic mode. The installed W4A16 Marlin path does not
  consult that flag, so enabling it alone does not establish QAT batch invariance.
- [Hazy Research, whole-GPU inference](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main):
  overlaps memory, compute and communication using a persistent instruction
  runtime. Its Llama workloads and large decode batches differ from Gemma QAT
  tool histories. Transfer mechanisms only after the PP6 trace identifies costs;
  do not transfer its speed or MFU numbers to this workstation.

Runtime profiles/caches remain on `/alex/gemma_swe_artifacts/31b_mfu50_20261018/`.
Lightweight requests, responses, logs, source snapshots, audits and failures are
retained here; large traces/counters remain external with hashes.
