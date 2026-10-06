# BF16 serial learner execution controls and CPU evidence

The separate BF16 rank32 learner now has a parent launcher, executor, instrumented worker and resource monitor. Its CPU checks and two CLI dry runs pass. This supplies execution controls for the intended 32k training path; real CUDA, policy parity, genuine rollouts and target-length training remain unqualified. [The machine assessment](qat_recomputed_serial_execution_v1_cpu_candidate.json) binds the exact source versions, commands and evidence.

## Source and numerical scope

The [final draft manifest](../experiments/RECOMPUTEDSERIALGPU2/manifest.json) binds 68 sources, including every source in the frozen [56-source BF16 learner](qat_recomputed_serial_update_v1_cpu_candidate.json). The learner's numerical code is unchanged. Its rank32/alpha64 BF16 adapters, nested checkpoints, explicit CPU activation storage, one-real/five-short-pad schedule, K=6 binary advantages and scoped backward helper remain selected.

The draft has `inputs_bound: false`, missing preparation hashes and null review/prerequisites. It has never launched. Binding real inputs or changing the backward/update mode changes the control digest and requires a fresh approved manifest. The initial draft and its archived sources are preserved separately.

## Execution and resource controls

The parent validates source hashes, raw preparation evidence, numerical prerequisites and fresh exclusive resources before acquiring a lease. Executor and workers repeat semantic checks. An all-equal reward group writes a zero-variance skip before a GPU lease or controller starts.

The executor waits for the parent. The parent records the original unit invocation, PID, start ticks and cgroup, partitions its resource limits, starts the bounded support monitor, verifies monitor readiness, then atomically publishes worker readiness and the learner admission. Failure revokes the owned admission and stops the exact owned unit. PID reuse, invocation turnover and foreign GPU processes cannot authorize a stop. No automatic retry is configured.

| Resource | Proposed bound |
| --- | --- |
| GPUs | All six physical GPUs 0–5 with exact UUIDs |
| Main process | 16 CPU threads and 160 GiB memory limit |
| External monitor | 1 CPU thread and 1 GiB memory limit |
| Total lease reservation | 17 CPU threads and 161 GiB host memory |
| Per-GPU allocator caps | 22/22/20/20/20/22 GiB |
| Communication | Port 29676; zero Docker slots |
| Main and support lifetime | 7200+90 and 7380+90 seconds respectively |

The main limits are reduced and verified before support starts and workers are released. The monitor uses system Python and standard-library hash checks; it avoids loading Torch or reconstructing large rollout files inside its 1 GiB budget. It observes source drift, owned worker CPU progress, selected GPU processes/utilization/free memory, swap, host headroom and disk floor. Actual systemd resource partitioning has only been mocked in these CPU checks.

The worker preserves the learner math while recording load and backward phases, allocator/physical-free observations and the first segment's actual dispatcher trace. Terminal validation requires original process/cgroup cleanup, empty selected compute GPUs, free communication port, all six raw rank reports and unchanged 0.02 mean/0.10 maximum nat policy gates. Update mode additionally requires six optimizer/RNG state hashes. These are implemented controls awaiting actual execution.

## Checks and repairs

The [source version record](../experiments/RECOMPUTEDSERIALEXECUTIONCPU1/final_source_record.json) preserves initial, publication-fix and final 68-source archives. Thirteen distinct checks passed across 21 passing test executions. They were not all run together against final source; later checks target the changed controls.

| Command group | Actual result | Scope |
| --- | --- | --- |
| Initial checks | 11 pass, 0.909 s | Meta factory routing, CPU backward/storage, preparation and prerequisite fault fixtures, ownership, readiness and source/resource drift |
| Publication regression | 1 fails, 0.008 s | Reader can see incomplete readiness JSON before the original writer finishes |
| Publication repair checks | 3 pass, 0.087 s | Atomic publication and affected parent/timeout behavior |
| Resource partition checks | 2 pass, 0.082 s | Main plus external-monitor budget and parent readiness |
| Final control checks | 5 pass, 0.120 s | Zero variance before lease, parent transaction, final draft drift, raw actor parity binding and required 32k backward before optimizer |
| CLI dry runs | Both exit 0 | System and benchmark Python validate the final source/control draft with no GPU admission or learner launch |

The publication repair fsyncs a temporary JSON file, then uses a hard link to publish the complete final file without overwriting an existing result. The failed regression, raw stdout and passing repair commands remain available. The main plus monitor accounting and lightweight monitor checks were subsequent changes to the shared contract, parent and tests; the frozen numerical learner and worker wrapper did not change. No full intermediate resource-partition source archive was saved; the final archive and targeted final checks cover the completed version.

## What the CPU evidence establishes

One test constructs the real 60-layer BF16 meta topology before a deliberately mocked weight-loader cutoff. Another profiles actual tiny two-layer BF16 CPU backward and native input-storage expiration while retaining the policy. The earlier [36-case 60-layer CPU lifetime witness](qat_recomputed_serial_update_v1_cpu_readout.md) remains separate evidence.

Preparation tests fabricate six episode/verifier records, selected probabilities and policy labels. Prerequisite tests reference real frozen NATURAL17 actor arrays but fabricate learner scores, CUDA trace/tensor payloads and approval records; kernel validation is mocked in the fixture. Ownership, systemd and readiness records are also mocked. The CPU profiler's `gpuGetDeviceCount` code 100 diagnostic occurred with CUDA hidden and uninitialized and remains in raw stdout. It is not an actual CUDA result.

No real QAT values, FSDP/GPU backward, genuine reward group, D2H-copy lifetime, measured target-length memory, GPU utilization or training duration follows from these tests. No update, serving synchronization, distributed restart, pilot or held-out quality was executed by this package.

## Required next evidence

Supply a genuine same-task K=6 preparation with binary verifier outcomes, exact captured IDs/logprobs and per-request input/output budgets. Supply a correct BF16 natural-action replay producer; the older 43-source replay uses FP32 adapter arithmetic and cannot qualify this BF16 learner. Actual tiled CUDA forward/recompute/backward on both GPU types and raw full-policy parity remain prerequisites.

Bind those inputs and approvals to a new manifest and obtain independent exact-package review before fresh exclusive six-GPU admission. Measure no-update BF16 backward at 32768, actual collective normalization/accumulation, host/GPU/D2H lifetime and wall time, then a justified 65536 combined case. Reviewed target-qualified 32k backward must precede optimizer mode.

The full objective still includes genuine segmented-GRPO update/export/server synchronization, six-rank checkpoint/resume continuation, measured pilot and held-out quality, summary fidelity, complete controlled 262k append versus 32k recent/summary inference and actual 32768 input plus 32768 output in one serving call. These controls and CPU fixtures do not complete that objective.
