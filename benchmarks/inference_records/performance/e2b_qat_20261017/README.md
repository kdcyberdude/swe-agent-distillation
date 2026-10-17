# E2B QAT: concurrent official ADK inference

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
partial evidence retention. This launch change is not deployed in a measured
GPU run yet.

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
length stops. This provides1,221 reference-correct cases that future candidate
quality gates must preserve. Generation/grading took1,468.9seconds; whole job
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

The next diagnostic is V14:128 sessions per GPU, prefill budget8,192,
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
cancellation. Actual GPU throughput/context stability and full matched
candidate quality remain pending. Submit the prepared fixed configuration with:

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

An independent
[checkpoint shape audit](preparation/checkpoint_matrix_shape_audit.json)
reads only tensor metadata and16-byte original shape tensors. Its1,876,819,968
quantized projection parameters give exactly3,753,639,936 FLOPs per useful
query, matching the architecture-derived ledger. The BF16 vocabulary head is
counted separately per sampled token. This checks accounting, not performance
or numerical model accuracy.

Completion requires a clean600-second interval after warm-up with useful MFU
above50%, including all ten one-minute windows, prefill/generation rates,
board power/energy and DRAM/PCIe counters. Full matched QAT quality checks must
show no reference-correct case becoming incorrect. The goal remains active.
