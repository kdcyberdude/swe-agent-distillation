# Gemma vLLM / Mirage inference comparison

`inference_adk_qat_run.py` measures the competition-permitted
`gemma-4-e2b-it-qat-w4a16-ct` checkpoint through concurrent official ADK
task loops, with TP1/PP1/DP6 and a32,768-token ceiling. Local adaptive compaction
starts at24,000 tokens and backs off by1,000 after a context rejection or a
truncated/oversized summary. The process-safe learned trigger persists across
later runs; official actor/summary requests are checked with the actual server
tokenizer and usage. Summary success requires a completed official compaction
event, natural stopping and combined input/output within32K. Failed tasks retry
from their original input, preserving every attempt. This is a local host policy.
The current run starts directly at batch12 perGPU, up to72 concurrent ADK
sessions, within the declared host RAM budget. `batch_size_per_gpu` and the
native `--max-num-seqs` setting must match. No batch calibration or automatic
sweep runs before inference. The earlier tuning source and partial results
remain retained; revisit batch size using actual-run evidence when needed.
Its queue-owned600-second baseline records board energy,
DRAM/PCIe counters, useful dense-equivalent BF16-reference MFU, and separate
provider-interval MFU bounds. Usage, compaction and routing records are retained
with each episode. This is
a new QAT cohort; earlier E2B BF16 speeds/MFU do not transfer to it. Run CPU
guards with `test_inference_adk_qat_run.py`; organizer integration checks are in
`benchmarks/tests/test_official_adk_runtime.py`.

The [closed batch12 QAT run](../inference_records/performance/e2b_qat_20261017/README.md)
measured 2,449 output tokens/s, 4.51–4.62% useful BF16-reference MFU and 1,494 W
across six boards. Adaptive compaction learned 22,000 tokens, with 51 successful
summaries at that threshold. Initial context-guard failures keep this run
provisional; the original failed attempts and validity flag remain retained.

The next optimization cohort continuously refills completed ADK lanes from
their original task inputs, archiving each completed/failed/interrupted attempt
before a task can repeat. Canonical task numbers and GPU affinity remain fixed;
no generated patch becomes an input. This measures continuous real-tool load
and must be labelled separately from the finite 129-task score. The finite
baseline's uncached prefill rate was 7,004 tokens/s; prefill represented 69% of
its useful matrix FLOPs, and several engines had no work in the late minutes.

Two bounded 120-second controls compare batch12/prefill2048 with
batch24/prefill8192, without a sweep or changes to weights/precision, generation
or tool policy. The versioned specifications are under
`e2b_qat_20261017/preparation/continuous_b12_p2048_120_v5` and
`continuous_b24_p8192_120_v6` in the performance records. These short diagnostics
are cheaper than a final sustained run and cannot establish the MFU milestone.
The controller now records uncached prefill tokens/s and ten one-minute useful
MFU bounds in a 600-second run, alongside generation speed, power and bandwidth.
Minute bounds retain unfinished/boundary-crossing work; assigning whole request
work to its completion minute is only a diagnostic. The target requires a clean
600-second window with useful MFU above10%, including all ten minute windows.

The [vLLM0.30 tuning guide](https://docs.vllm.ai/en/v0.30.0/configuration/optimization/)
describes the throughput/latency tradeoff of the prefill token budget and the
CPU needs of data parallel serving. The installed image's dense-model path in
`vllm/v1/engine/core.py` reconfigures independent DP ranks; the synchronized
`DPEngineCoreProc` path asserts an MoE model. Adding peer-to-peer transfers does
not address the observed empty queues in this dense E2B layout.

Current E2B QAT functional quality compares paired accuracy and uncertainty;
individual answer swaps do not automatically fail a candidate.
`inference_adk_qat_quality_stats.py` reports paired score intervals, exact
McNemar tests and per-benchmark simultaneous intervals. A nonsignificant
difference is not proof of non-inferiority. The original1501-example decoding,
caps, checkpoint and GPU routing remain fixed; original receipts are retained.
The [research protocol and current analysis](../inference_records/performance/e2b_qat_20261017/preparation/paired_accuracy_v36/research_protocol.json)
classify V10/V16 as inconclusive, with no nonzero loss allowance selected.
Run `test_inference_adk_qat_quality_stats.py` and
`test_inference_adk_qat_quality.py` in the CPU pytest environment above.

Use `inference_adk_qat_readout.py JOB_DIRECTORY ... --output REPORT.json`
with the benchmark Python environment to compare closed jobs. It verifies
archived queue source pins and writes JSON plus CSV containing useful MFU,
uncached prefill and generation rates, board power/energy and aggregate plus
per-GPU DRAM bandwidth. The milestone flag rejects short windows, context
failures and any one-minute lower MFU bound at or below10%.
Its regression is `test_inference_adk_qat_readout.py`.

`inference_adk_qat_scheduler.py` is a read-only native AsyncScheduler observer
for tighter useful-work bounds, including unfinished model calls. It binds the
original checkpoint config bytes because HF normalization omits some raw Gemma
fields. CPU fixtures cover cache hits, chunked prefills without sampled tokens,
decode, native forwarding, padding and cancellation. Run
`test_inference_adk_qat_scheduler.py` with the same CPU pytest environment.
The original failed profile remains retained. Version8 adds a bounded25-step
native Torch trace at batch24/prefill2048; it is a diagnostic, not a final
600-second qualification. The current two short controls are below the target.

The active real-ADK work targets E2B small at32K, using10-minute performance
windows and dynamic tool histories. Earlier31B QAT and Qwen records remain
retained. The user cancelled Qwen validation and its automatic successors;
resume that campaign only on a new explicit request.
Larger historical contexts remain retained and new larger-context runs are
deferred. Compaction is24,576 at32K. Actual context occupancy is recorded; a
configured ceiling does not prove useful long-context work. Fixed-length cold
measurements remain separate controls. No optimization has passed all promotion gates.

The current priority is full32K E2B qualification; new larger-context runs are
deferred. The user shortened performance windows from20to10
minutes on16October. The `_10m.py` controllers enforce600seconds after readiness;
functional corpora, seeds, stopping policies and quality gates are unchanged.
Valid first600-second slices of closed older runs are reused and explicitly
labelled as derived windows. The historical `inference_qwen_functional_follow.py`
CPU successor audited closed frozen quality shards before their next bounded
GPU shard. That campaign is now cancelled. Its retained source preserves the
original full policy and full-corpus grader. Its CPU
regressions run with `uv run --no-project --python benchmarks/.venv/bin/python
--with pytest python -B -m pytest -q -p no:cacheprovider
benchmarks/training_perf/test_inference_qwen_functional_follow.py`. Original runs and live workers' source pins remain
intact. See the [current results](../inference_records/performance/adk_inference_20m_20261016/README.md).

The unqualified `inference_qat_full_input_probe.py` experiment isolates a native
TP2 projection partition for31B QAT. It gathers the complete original BF16
input, computes separate output rows using unchanged packed int4/group32
weights and scales, then gathers those rows. Its bounded nativeTP1/nativeTP2/
experimentalTP2 phases compare six actual inputs against complete original
FP64 references and measure standalone calls including communication. This is
native parallel-layout research, not a Mirage kernel or a persistent megakernel.
Original model-quality failures remain binding; operation results cannot promote
the configuration. Run its CPU checks with:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_inference_qat_full_input.py benchmarks/training_perf/test_inference_qat_full_input_probe.py
```

The current probe covers M1 decode only; prefill/batch arithmetic, full functional
coverage and final600-second comparisons remain separate required stages.
The first GPU attempt stopped at the nativeTP2 control's numerical failure;
the experimental partition did not execute. Its
[independent failure audit](../inference_records/performance/adk_inference_20m_20261016/preparation/31b_full_input_projection_failure_audit_v1.json)
also records a separate unavoidable BF16 representation floor at one native
output. The frozen thresholds stay unchanged; no automatic retry is admitted.

`inference_e2b_offline_batch_control.py` diagnoses the retained case85 API
regression using its exact original six companions on physicalGPU1. Its same
MP0 engine runs B6/B1/B6/B1 with the original configuration and natural512-token
sampling policy. It is a24-response diagnostic, not another full qualification
attempt. The actual CPU image/command/reference gates and five CPU regressions
must pass before its bounded queue admission. Run the regression file
`benchmarks/training_perf/test_inference_e2b_offline_batch_control.py` with the
same CPU command environment. Original case408 and case85 failures remain
binding regardless of this diagnostic's outcome.
This control has now passed all24 functional checks, with exact repeats within
each B1/B6 mode; case85 remains correct in both modes. The earlier API loss
therefore remains unexplained by B1 size alone. No serving policy is promoted.

`inference_adk_31b_b1_functional.py` qualifies the original PP6 native API with
one global request in flight. Its37-response growing-history screen and24
original-companion canary have passed an independent closed-prefix audit;
the unchanged1,501-example check is independently closed and qualified with
1280GSM/160HumanEval/18retrieval and no original-correct losses. Future candidates
preserve the new1458-correct B1 reference, including newlycorrect GSM340. The failed B6 API policy remains rejected.
`inference_adk_31b_b1_audit.py` is its queued CPU successor. After terminal
generation it runs the independent full/partial audit, reuses the24 previously
audited canary grades only after prefix/hash checks, and retains the parent and
run. Failed generation or incomplete coverage stays unqualified; it admits no
GPU successor. Four CPU closure tests pass in
`test_inference_adk_31b_b1_audit.py`.

`inference_adk_31b_qualified_native_10m.py` prepares the matching real10-minute
baseline after that independent audit passes all1,501 cases. It preserves the
original serial actor campaign and hardware observer, binds every quality
evidence/source hash and serving setting, and uses explicit canonical GPU UUIDs
inside Docker. Numeric device ordinals would give a different pipeline order.
Its ten CPU guards and actual frozen normalization/Docker checks pass. The
600-second measurement is closed and independently audited with fullhardware
coverage:7019.54prefill tokens/s,48.265decode tokens/s and1442.57W.
`preparation/prepare_31b_qualified_native10m_v4.py` is the retained admission
helper. It reuses2173validated closed compiler files in a private cache.

The [31B MFU-above50 campaign](../inference_records/performance/31b_mfu50_20261018/README.md)
reconstructs useful prefill/decode work from that qualified baseline and retains
new bounded PP6 profiling and request-isolation experiments. The actual baseline
uses Model Runner V2, with seven concurrent batch-queue entries for PP6. The
partial profiler attempt failed during a native Kineto restart; its six useful
rank traces, output/logprob drift and empty fragments remain retained. A separate
same-engine native/request-isolated/native screen keeps original projection
matrices and arithmetic while overlapping independent requests. No candidate or
50% milestone is qualified; all original functional and sustained gates apply.

`inference_adk_e2b_eager_canary.py` closed before HTTP with an instrumentation
failure. The admitted `inference_adk_e2b_eager_canary_v2.py` preserves its bounded
screen and adds only a read-only native worker identity RPC: original
BF16/engine42/0.8 memory plus native eager, one sticky request per GPU,
at most12 responses including both known failures85 and408. Its CPU controller
and host/image routing-source checks pass;12newCPU checks reject wrong actual
rank/UUID/PID/nativepolicy and foreign owners. No automatic full retry is admitted.

`inference_adk_31b_pp6_softcap_screen.py` prepares a short same-engine
native/Mirage/native comparison after a complete independently audited native
B1 baseline. It binds the entire serving configuration to that audit, requires
native-zero and GPU5-only positive device-counter deltas, and preserves the
original six histories, exact outputs/top5/logprob tolerance, cache work and
raw zero-preemption gates. The observer separately checks actual BF16/FP64
softcap inputs. The PP6 worker reuses the original qualified softcap library;
the actual PP6 integration has now passed54matchedresponses plus3warmups and
one complete actual native-BF16/FP64 softcap audit. The measured modeltime ratio
is0.99922, so it receives no expensive fullquality/final600s followup. This is a selected kernel, not a full persistent model megakernel.
Run its CPU regressions with:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_inference_adk_31b_pp6_softcap_screen.py
```

`inference_adk_qwen_quality_mode_matched.py` reuses the unchanged eager API
comparison in the frozen full-quality engine mode: seed42, APC off, explicit
async scheduling, BF16 activations, FP32 SSM, BF16 KV, original FP8/MTP4/xhigh,
and TP1/PP6. Its13 CPU cases reject configuration drift before startup; actual
original checkpoint/cache hashes, frozen normalization/Docker arguments and
the installed image's CLI grammar also pass. The CPU parser uses an explicit
CPU platform default and proves no CUDA capability or model startup. Earlier
CPU import/device-default failures are retained. The bounded GPU screen is
closed and independently audited:162 measured responses plus3 warmups pass,
with6.1–6.7% matched-request gain and equal aggregateMTPwork in actualquality
mode. All96active checkpoint/nativeBF16/FP64 bindings pass. This is a short
comparison, not a final600-second actor window or fullfunctional qualification. The earlier7.9–8.3% API gain
used engine0/APC on and cannot be transferred to this mode. Run the new guards
with the same CPU environment and
`benchmarks/training_perf/test_inference_adk_qwen_quality_mode_matched.py`.

`inference_adk_mtp_work.py` independently reconstructs proposal iterations,
draft tokens, accepted tokens and all four accepted-position counts from raw
before/after metrics. Ten CPU cases cover counter reset/loss, invalid values
and inconsistent proposal/acceptance work. The old eager API screen has exactly
equal aggregate work in all three phases for each policy; coherent changed-work
mutations are detected. The new quality-mode auditor requires this equality
before attributing a gain to kernels. Counts cover each18-request policy;
individual proposal traces were not captured. Run
`benchmarks/training_perf/test_inference_adk_mtp_work.py` with the CPU command.

Qwen's current requested reasoning effort is **xhigh**, replacing medium at the
user's request. New prompts, baseline and quality runs use the official xhigh
template with thinking and thinking preservation enabled, original FP8, MTPk4,
BF16 KV and the same32K ceiling. Earlier medium results and pinned source
snapshots retain their original setting; they are not an xhigh comparison.
`research/inference_qwen_baseline_xhigh_20261015.json` pins the amended contract.
The harness rejects a medium contract or saved medium prompts for new Qwen runs.

The 15 October 2026 comparison starts with the installed vLLM 0.30.0 and the
unchanged local `gemma-4-E2B-it` BF16 and `gemma-4-31b-it-qat-w4a16-ct` checkpoints.
`inference_bench.py` runs only through the bounded GPU queue. Its six-GPU suite
uses E2B replicas on physical GPUs 0–5, followed by 31B QAT pipeline parallelism
across all six GPUs. GPU6 is excluded. Six-way tensor parallelism is invalid
for these models' attention-head counts. Replica timing phases are synchronized;
`small-cluster.json` measures total generated tokens divided by their actual
shared makespan. It does not add individual engine medians.

Runtime evidence and per-run caches live under
`/alex/gemma_swe_artifacts/mirage_inference_20261015/` and the queue's immutable
job directories in `benchmarks/results/training_perf/gpu_queue/jobs/`. The stock
job is `gemma-vllm-six-baseline-20261015-v5`; v1–v3 were replaced before launch.
V4's retained startup failure exposed a Unix socket path exceeding Linux's
107-byte limit, before model loading. V5 uses a unique short RPC/TMPDIR directory
on the artifact disk, recorded in `ipc.json`. Compiler processes are capped per
engine; the chat template explicitly returns token lists for Transformers 5.17.
V5 retained all 63 timing samples with zero preemptions and seven finite chat
cohorts before a PP6 profiler worker crashed. Its outer job was stopped with
exit -15 after hanging; it remains failed. `measurement_audit.json` hashes the
complete pre-profiling evidence separately. See the retained
[results](../inference_records/performance/mirage_20261015/README.md).
The user explicitly prioritized inference qualification and authorized stopping
the intervening training jobs. Their queue parents were stopped with receipts;
their checkpoints, inputs and partial results remain intact.

## Measurement contract

- Original weights, checkpoint quantization, BF16 activations and BF16 KV cache;
  no requantization, speculative decoding, adapter changes, or altered attention.
- Combined context ceiling 32,768; actual prompt cohorts are 1,024 tokens at B1,
  4,096 at B6, and 31,488 at B1, each with 128 generated tokens.
- Cold prefix cache, one warm-up per shape, three repeats. Greedy generation
  ignores EOS for fixed-work performance samples. Natural stopping is retained
  in the separate chat-template quality screen.
- Retain exact prompt IDs, generated IDs/text, checkpoint metadata, source hash,
  versions, preemptions, TTFT, prefill time, decode rate, and wall throughput.
  Decode rate excludes the first generated token. Wall throughput includes
  scheduling and prefill. Profiles are separate instrumented requests after all
  timing samples finish, reusing the loaded engines.
- A small retained greedy/top-5-logprob screen supports regression detection;
  it cannot by itself establish unchanged general model quality. Arithmetic
  candidates also require represented-input native/candidate/high-precision
  checks and broader held-out evaluation before adoption.

Run CPU checks before GPU admission:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_inference_bench.py benchmarks/training_perf/test_inference_compare.py
```

`inference_compare.py REFERENCE CANDIDATE --output REPORT` requires identical
checkpoint metadata, exact prompt cohorts, and matching generated work. It
reports performance separately from the retained quality screen. It refuses
missing repeats and preempted samples. The retained model screen requires
identical greedy tokens in every timing scenario and chat probe, matching top-k
sets, and common-token logprob error <=0.0005. These frozen screen criteria do
not replace broader held-out evaluation for an arithmetic change.

The fresh stock-before control reproduces all E2B timing-scenario greedy outputs
and approximately reproduces speed, but its separate mixed chat cohort differs
from the original stock run. Thus a failed chat screen alone cannot attribute a
change to an optimization. The original frozen screen remains reported.
`inference_repro.py` prepares B1/B3 stock-before/Mirage/stock-after probes with
`VLLM_ENABLE_V1_MULTIPROCESSING=0`, retaining the same arithmetic kernels while
making offline admission deterministic, as described in the
[vLLM reproducibility documentation](https://docs.vllm.ai/en/stable/usage/reproducibility/).
Scheduling is a hypothesis until the diagnostic runs. Broader paired quality
generation also records and requires this fixed scheduling configuration;
the original performance baseline is unchanged.
The first fixed-scheduling attempt exposed optional `RequestOutput.metrics=None`
when timing logs are disabled. Its failed receipt is retained, and the first
QAT quality screen was stopped before encountering the same recorder error.
The serializer now preserves missing optional metrics, with a CPU regression;
timing logs are enabled explicitly in both quality workflows. V2 retries retain
the same prompts and numerical criteria.
The v2 reproducibility/profile run completed. Both repeats match exactly within
each native engine for all B1/B3 cohorts. Native fresh-engine GPU0 probes differ,
but that comparison also changed whether profiling was configured; its cause
is not isolated. The probe now matches profiling configuration across all phases
and rejects a mismatch, with a regression test. Old v2 evidence is preserved.
The already matched unprofiled stock-before/stock-after sequence independently
records native output variability. No exact-output threshold was relaxed.

`inference_profile.py TRACE... --output REPORT` reads plain/gzipped PyTorch
Chrome traces. It reports exact kernel names, counts and durations separately
from the per-device union of activity intervals and gaps. Overlapping kernels
are not counted twice in the activity union. NCCL waiting kernels still count
as active events; these figures do not establish useful MFU.

## Mirage source and compatibility

The isolated checkout and environment are `mirage/` and `venv/` under the
artifact directory. Upstream `mpk` resolves to
`f9eb70c254acefc9f3667b2a973d0dcf25471fce`; the Apache license and submodule pins
remain in that checkout. Build-only edits cap `make` at two jobs and target SM89
and SM120. Dependencies are installed only in the isolated environment, which
inherits the existing PyTorch/vLLM packages. GPU execution is still subject to
the queue. Compilation is not numerical or performance qualification.

The pinned upstream model registry has no Gemma builder or packed W4A16/Marlin
task. Its dense MPK dispatch rejects SM120 and its sliding-window attention
requires SM100. A complete Gemma port must preserve mixed attention head
dimensions, partial RoPE, norms, logit softcapping, and E2B's shared KV and
per-layer embeddings; a Qwen/Llama demo is not a valid substitute. These gaps
do not rule out isolated Mirage-generated operations inside native vLLM.

`mirage_sm120.patch` is a reviewable patch against that exact upstream commit.
The superoptimizer port selects its existing SM89 `mma.sync`/`cp.async` lowering
for SM120, compiles explicitly for the actual architecture, and uses the 99-KiB
per-block limit documented in the
[NVIDIA tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).
It also follows PyTorch's current stream and permits explicit-target compilation
without a CUDA-device probe. Full-model MPK dispatch guards stay unchanged.

`mirage_projection.py --compile-only --target 120 --output OUTPUT` generated and
compiled actual BF16 projections at K/N=1536/6144,12288/1536,5376/21504 without GPU
execution. All three use FP32 tensor-core accumulation and 33,408 shared-memory
bytes. The same three compiled for SM89. Receipts are `compile_sm120_v1/` and
`compile_sm89_v1/` under the artifact directory. The 5376/21504 case is a synthetic
BF16 code-generation check, **not** a replacement for the QAT projection.

The execution screen retains represented inputs, native/candidate outputs and
FP64-reference errors, including fresh inputs on a nondefault CUDA stream.
Frozen preliminary limits are relative L2 <=0.01 and max error/reference RMS
<=0.1. Timings are repeated CUDA-graph operation timings with hot weights;
they cannot establish a full-model speedup or unchanged model quality. The
first execution attempt failed at dependency admission, and the second could
not locate nvcc. The corrected v3 screen completed on physical GPU0 and GPU2
using the benchmark's Torch 2.13 package. All projections passed preliminary
FP64/error and fresh-stream checks. The Gemma norm mode matched native BF16
outputs exactly in both retained B6 hidden-size cases on both architectures;
legacy rounding differed on 1,930/9,216 and 7,433/32,256 elements. These remain
operation checks, not model qualification. The initial wide down projection
was slower; it must not be integrated on this evidence.

`mirage_projection_tune.py` targets actual merged wide E2B MLP shapes
1536/12288, 1536/24576 and 12288/1536. N16/32 and K256/512 tiles, plus
N8,K512/1024 down tiles, address the original 24-block grid; N8 provides 192
blocks. Including the original controls and full output heads, all 38
architecture/shape/tile combinations passed CUDA compilation. The tiling recipe batches 100 operations
inside one CUDA graph to amortize Python replay cadence, alongside individual
operations after a 256-MiB L2 eviction. Eviction time is excluded. Earlier
single-operation graph-replay timings are preliminary; they cannot establish
a fast-kernel gain independently of host submission gaps. No full-model
Mirage speedup is established.

The full 262,144-column head exceeds Mirage's 2-GiB graph allocation limit for
31B; an initial CPU compilation crashed before CUDA and is retained. The
`PartitionedHead` adapter uses four independent 65,536-column views with the
complete K reduction in each, then concatenates their outputs. The packed QAT
linears remain native; the checkpoint explicitly excludes its BF16 output head
from quantization. These head variants passed the operation numerical screen
but none reached the frozen 1.1x cold-operation admission threshold.

The completed tuning stage of `gemma-vllm-mirage-sequence-20261015-v1` executed
all 38 variants on physical GPU0/SM120 and GPU2/SM89, with finite represented-input
FP64 errors and fresh nondefault-stream checks. Three E2B shapes qualified on
SM120 (cold-operation ratios 1.57x, 1.26x and 1.49x); none qualified on SM89.
These ratios admit model testing only.

`inference_mirage_worker.py` integrates selected operations through a CUDA custom
operator with a fake implementation for vLLM compilation. Only contiguous BF16
B1 inputs and unquantized MLP/output-head methods are eligible. Other inputs
use the original method. Selection requires a completed, hashed tuning result;
runtime dependencies are pinned. After each timing cohort, untimed worker RPCs
retain actual activation/native/candidate/reference tensors and their errors.
No operation or model is enabled in the production configuration.

`inference_sequence.py` holds one bounded six-GPU lease for tuning, a fresh
stock control, guarded Mirage inference, weighted PP6, NCCL TP2/PP3, and a final
stock control. The three previously pending standalone recipes were withdrawn
before launch, with their immutable sources and withdrawal receipts preserved.
Stage failures retain partial evidence and do not permit promotion.
The v1 sequence completed successfully with 198 timing samples in 1,853.5s.
The guarded Mirage trial was about 1% slower for B1 on SM120; it remains
disabled. Actual activation errors passed the preliminary gate, but operation
gains did not translate to a model gain. Native TP2/PP3 with NCCL measured
1.444x/1.163x/1.090x short/batch/long wall throughput; quality remains open.
Weighted PP6 improved B1 but regressed batch throughput. Exact comparisons,
source snapshots and all partial attempts are retained with the stock evidence.

Those initial Mirage timings include activation-copy instrumentation. A separate
`inference_mirage_ablation.py` run is queued with fresh native-before/after and
matched copies-off/on model trials. The selected arithmetic kernels, checkpoint
and workloads stay identical. Copies-off explicitly records that it has no
fresh activation audit; it cannot treat uninitialized input buffers as evidence.
The default remains copies-on, preserving historical behavior. Ten worker CPU
regressions pass, including this guard. No inference gain is attributed to
removing those copies from operation timings alone. The ablation completed in
809.0s with216 timing samples. Six-GPU short/batch/long throughput is949.53/
2533.08/247.20 native-before,950.61/2541.78/247.39 copies-off,949.70/2535.85/
247.24 copies-on, and949.40/2537.74/247.30 native-after tokens/s. Copies-off
changes fleet throughput by at most0.35% against these controls; per5090 native
short rates drift about1%. Long B1 per5090 remains slower than native. No
useful fleet gain is established, and no full Mirage quality run is admitted.
NativeGPU2 short/batch greedy timing outputs also vary here, reinforcing the
limits of attributing output differences from a failed screen alone.

`mirage_gemma_norm.patch` adds `PersistentKernel.gemma_rmsnorm_layer` with the
native cast between FP32 normalization and BF16 weighting. Existing Mirage
RMSNorm behavior is unchanged. It uses the 128-thread SM89/SM120 worker path,
requires contiguous BF16 inputs and checks the shape/stride contract before
registering a task. Real frontend/C++ task-code generation checks passed for
both hidden sizes and B1/B6; padded rows and implicit casts are rejected.
These checks run in the isolated Mirage environment:

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python /alex/gemma_swe_artifacts/mirage_inference_20261015/venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_mirage_gemma_norm.py
```

The CPU represented-input receipt `rmsnorm_staging.json` demonstrates why this
is necessary: the one-cast expression differs on 279/1536 and 1175/5376 elements
in the retained synthetic cases, while native staging matches the staged FP64
reference there. These are CPU algebra results, not compiled GPU/model results.

E2B's existing vLLM `kv_sharing_fast_prefill` is a separate native candidate:
later shared-KV layers need only prompt positions contributing output logits.
`--small-fast-prefill` enables that path explicitly. It is disabled in the stock
baseline. The measured candidate improved batch/long wall throughput by about
1.38x/1.62x but failed the frozen model screen on every card; do not adopt it. Any
gain from it must be reported separately from Mirage.
It does not preserve logits for every prompt position, so it must remain off
for workloads requiring full prompt log probabilities or EAGLE verification.

`--large-tp 2` tests native TP2/PP3 on all six GPUs. The first attempt failed
before inference in custom_all_reduce.cuh:164. `--disable-custom-all-reduce`
selects NCCL for its bounded retry. Stock E2B without fast prefill is repeated
in the surrounding controls. Neither topology has been promoted.
`inference_weighted_pp.py` separately preserves PP6 and assigns layers
14/14/6/6/6/14 to physical GPUs0–5, moving more work to the measured faster
5090s. Its installed-vLLM partition preflight covers all 60 layers exactly.
It is a native alternative requiring matched timing and quality checks.

`--large-layout dp3 --models large` tests three independent full QAT models on
the physical 5090s0/1/5 while reserving all0–5 for isolation. The tied embedding
reduces expected runtime text weights to roughly19GiB; actual32K fit and zero
preemption must still be measured. This cohort uses global concurrency3/6/3,
with exact global prompt IDs round-robin sharded across the three engines.
`--cohort large-dp3-control --models large` runs matching global work on PP6.
`inference_dp3_sequence.py` tests replica fit first, then the control, checks
checkpoint/version/config/prompt/output equivalence, and compares actual shared
makespan. Global3 short/long is distinct from the original global1 baseline.
Both layouts use the same memory budget, context, quantization and precision.
The first fit trial loaded the QAT model at18.4GiB but failed before inference:
vLLM requires6.42GiB KV space for32K, versus3.63GiB available at80% memory
utilization. This failed trial is retained. The completed retry uses92% for both
candidate and control, retaining BF16 KV and32K context. Measured DP3 versus PP6
wall throughput is179.44/120.00 short,169.07/123.93 batch and23.59/24.01 long
tokens/s: ratios1.495/1.364/0.982. Long-context throughput regresses, so this is
not the balanced candidate. These global3/6/3 results must not be compared as
equivalent work with the original global1/6/1 large-model baseline.

`inference_pipeline_screen.py` prepares a separate bounded native comparison:
fresh PP6, TP1/PP3 on physical5090s0/1/5, and TP1/PP2 on0/1. All six comparison
GPUs remain reserved. It keeps the original global1/6/1 workload,80% memory
budget, full-K QAT matrix products and BF16 KV, avoiding tensor-parallel sums.
Fewer interstage transfers and faster stages are hypotheses until measured.
The host restarted during PP2 after stock and PP3 completed. Matched short/batch/long
stock is47.59/124.00/17.86 versusPP3 60.25/115.38/16.85 tokens/s. PP3 gains26.6%
short but regresses batch/long. PP2 has only short/batch results (~59.98/101.16);
its long case and quality are incomplete. The reboot is recorded as an unknown
exit status, not success. No further pipeline quality run is admitted.

`inference_quality.py` stages broader paired E2B or PP6 31B evaluation using the full
public [GSM8K](https://github.com/openai/grade-school-math) and
[HumanEval](https://github.com/openai/human-eval) test corpora (1,319 and 164
examples). Immutable source commits, dataset hashes, a pinned Docker image and
resource limits are recorded under the artifact directory's `quality/`.
Generation sends only questions/function prompts to the model. A separate CPU
grader keeps reference tests outside those prompts and retained model-call
records; containers have no network/GPU, a read-only root, two assigned CPU
cores, 256 MiB RAM and a four-second independent lifetime bound. Fourteen CPU
regressions cover parsing and reference isolation; functional sandbox checks
cover correct/incorrect code, early exit, NumPy, GPU exclusion and timeout.
The paired gate rejects any newly incorrect example even if aggregate accuracy
is unchanged. Native fast-prefill, guarded Mirage and native NCCL TP2/PP3
generation are supported. Explicit frozen dataset indices permit a cheaper
screen while preserving each original dataset index in model-call records.
The completed32+32-example screens have zero stock-correct losses: E2B math is
29/32 in both variants and coding25/32 to27/32; 31B math and coding are31/32 in
both variants. Full paired evaluations are now admitted for E2B fast prefill and
31B TP2/PP3, with separate CPU grading after generation releases its lease.
Each adds18 synthetic retrieval examples near1K/4K/31.5K tokens, placing the
queried record at10/50/90% of the ledger with two seeds. Dataset hashes and
generation receipts remain local. References stay outside model-call records.
The full E2B run and CPU grade completed: math1131/1319 native versus1127/1319
fast prefill, coding131/164 versus128/164, retrieval18/18 in both. There are15
stock-correct losses (11 math,4 coding), so fast prefill fails the paired gate
and remains disabled. Exact retrieval outputs match in all18 cases. Math hits
the512-token cap in92 native and96 candidate cases; coding hits1024 in8 cases
per variant. These stopping limits are shared, not a claim about uncapped
reasoning quality. Full31B TP2/PP3 math is1279/1319 in both layouts, coding
160/164 native versus159/164 candidate, retrieval18/18 in both. One stock-correct
math case and one coding case become incorrect. Thus TP2 also fails the paired
gate and remains disabled. The staged common-input QAT reduction diagnostic
is not admitted for this rejected candidate; its CPU reference tests and
unlaunched recipes are retained. No candidate is promoted.

Pipeline-only quality successors are staged conditionally on measured speed.
They reuse the completed full stock PP6 generation after checking its completion,
dataset metadata and four file digests. Paired grading still requires every
prompt, model/runtime setting and expected GPU subset to match. Stock GPU
generation is not repeated or relabeled as new work. The14 CPU checks include
rejection of changed stock evidence before launching a model, along with TP1
and unchanged memory-budget requirements for the5090-only layouts. No pipeline
quality successor has been launched yet.

Before the full E2B run, `inference_prefill_batch_probe.py` checked the same
retained layer15 activations and original BF16 weights with native linear
operations at batch1 and2048, against represented-input FP64. All four
architecture/projection cases pass the frozen numerical limits. Batch shape
alone changes BF16 outputs: gate/up differs on18/19 elements and down on507/559
elements onSM120/SM89. Relative L2 errors are0.0016–0.0022 in these cases. This
is an operation check, not isolation of the first full-model divergence, and
does not establish functional quality. Functional scores cannot erase failed
output screens or establish unchanged quality for every workload.

Primary research: [Mirage source](https://github.com/mirage-project/mirage),
[MPK paper v2](https://arxiv.org/html/2512.22219v2), and the
[vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html).
Use measured traces to select candidate work and bound its possible end-to-end
benefit. No Mirage speedup or unchanged-quality result is established yet.

## Added Qwen3.8 FP8/MTP scope

The user added the official `Qwen/Qwen3.8-27B-FP8` checkpoint with **MTP k=4 and
medium reasoning**. The existing local `models/qwen3.8-27b` is BF16 and is not a
substitute. `inference_qwen_prepare.py` downloads the pinned official revision
`017b9c7af6b5689d5dd426a76e0bc077eb5ca20a` to the artifact disk and verifies every
file's size and SHA256, checking LFS digests against the official repository
metadata. Its28.77GiB includes the dedicated MTP file. CPU preparation runs
alongside Gemma generation within the queue budget; the HTTP attempt and its
partial files are retained before the bounded Xet transport retry.

`inference_qwen.py` prepares a separate stock PP6 baseline on physical0–5.
It preserves original block128 E4M3 FP8 weights/dynamic activation quantization,
BF16 KV,32K combined context, no adapters and cold prefix cache. The complete
chat template retains `enable_thinking=true`, `reasoning_effort=medium` and
`preserve_thinking=true`; only the public problem-statement body is sized to the
1K/4K/31.5K timing cohorts. Fixed-work speed samples produce128 tokens with
three repeats in two distinct modes: a greedy control and the model card's
thinking-mode sampling (temperature1, top-p0.95, top-k20, seed42). This gives18
timing samples and6 natural-EOS probes with8192-token allowances. Prefill,
decode and wall speed remain separate. Timing can measure reasoning tokens
before a final answer and is not answer-completion latency.

The baseline requires positive per-sample draft-token counter deltas and all
four draft-position counters, retaining raw metrics and acceptance fractions.
A configured drafter alone is insufficient evidence that MTP executed. No MTP
k reduction, reasoning reduction, FP8 KV substitution or checkpoint conversion
is an optimization candidate. The CPU setting/counter checks pass. All81 official files passed verification. The first GPU baseline failed during
warmup in CUTLASS block FP8 on the4090 stages; its native backend selection is
being investigated. No Qwen performance or quality result
is claimed. Primary references are the
[official model card](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) and the
[vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B).

The pinned Mirage `Qwen3Builder` loads `Qwen3ForCausalLM` and hardcodes a153600
padded vocabulary. This checkpoint has a248320 vocabulary,48 Gated DeltaNet
layers,16 full-attention layers and a dedicated MTP head. That builder is not a
valid architecture substitute. The inspected dense FP8 MPK task also uses the
SM100 tensor-memory allocator; the BF16 SM89/SM120 port does not qualify it for
consumer GPUs. Native Qwen target/draft execution remains the reference while
separate profiling identifies eligible work. No full-model Mirage support is
claimed from a registry alias or a successful BF16 compilation.

Qwen startup compatibility: the default CUTLASS block-FP8 warmup fails onSM89;
a native Triton-FP8 retry reaches GDN prefill, where automatic FlashInfer
selection also fails onSM89. Both failed jobs and fatal-error stops are retained.
Installed platform capability queries default to visible device0, which is a5090
in every rank, explaining the incompatible choices on4090s. The v4 compatibility
baseline explicitly selects installed native Triton FP8 and Triton/FLA GDN, with
original FP8 values/scales/dynamic activation quantization, FP32 SSM state,
BF16 KV, MTP4 and medium thinking. This is a compatibility baseline, not a
measured optimization over a successful default run. The fallback CPU contract
check passes; total distinct focused CPU checks are81.

The compatible Qwen PP6 baseline completed successfully in459.6s:18 timings,
zero preemptions, all six natural-EOS probes finite and with closed thinking.
Short/batch/long output tokens/s are55.16/161.75/28.17 greedy and61.67/150.40/27.66
with official temperature1/top-p.95/top-k20 sampling at seed42. All three repeats
match token-for-token within each of these fixed-seed cohorts. Per-sample MTP
draft/acceptance counters are positive and expose all four positions; accepted
fractions span51.2–74.7% greedy and60.8–65.7% sampled. Fixed-work timings generate
128 tokens and include prefill/scheduling and reasoning. They do not measure
final-answer completion latency or establish general task quality. A separate
profile now measures actual target/draft work before an optimization decision.

The separate Qwen profile completed in338.4s with12 CUDA traces across six
ranks and both prompt lengths. The native profiler repeats its first `short`
filename prefix; the retained chronological association, original calls and
completed outputs identify the two cohorts. FP8 projection sums on4090 stages
are longer than comparable5090 stages, with substantial pipeline NCCL waiting.
Overlapping kernel sums and busy time are not useful MFU. The native TP1/PP3
comparison on5090s0/1/5 and its PP6-after control both completed all worker
measurements before a comparison-parser failure. The
[closed recovery audit](../inference_records/performance/adk_inference_20m_20261016/preparation/qwen_prior_PP3_closed_timing_audit_v2.json)
checks155 retained files and reuses54 timings. Its medium-setting greedy rates
are63.64/197.23/24.74 and sampled62.00/178.02/22.54 tokens/s. Long-prompt prefill
is2.53s versus1.83s for native controls; long decode is about equal greedy and
11.5% slower sampled. Both candidate and freshnative fail the frozen output
screen, with different outputs/MTP work, so these rates are descriptive.
This older medium experiment does not qualify current xhigh/eager/API serving;
its original parser failure remains retained and nothing is promoted.

The original MTP fusion FC tensor is BF16[5120,10240], whereas most MTP attention
and MLP projections are FP8. `inference_qwen_mtp_fc.py` uses only that original
BF16 tensor, with five CPU-compiled SM120 tilings and a bounded represented-input
FP64/hot/cold operation screen completed on physical5. All five operation gates
pass; the best cold ratio is1.047x, below1.1x model admission. No FP8 conversion or model
hook is introduced. Synthetic input checks do not establish actual-activation
or full-model quality. The full Qwen architecture remains unsupported by the
pinned Mirage full-model builder.

## Realistic tool-history replay

`inference_tool_data.py` selects six distinct retained mini-SWE-agent actor
histories and three consecutive tool turns per session. Their first-call targets
are4K/8K/20K/24K/25K/26K; selection uses actual tokenizer lengths with no padding,
message removal, or truncation. Only actor messages are rendered with the
retained bash schema. Grading logs, reference patches and verifier files are
never inputs. Source paths, canonical task numbers, hashes and exact prompt IDs
are retained. The two Gemma tokenizers have identical vocabularies but different
configuration metadata and slightly different tool templates; prepare each
model's workload separately.

`inference_tool_replay.py` runs new **native APC-on baselines** on physical0–5.
E2B pins a whole conversation to one replica, including growing follow-ups;
31B and Qwen useTP1/PP6. Each engine runs cache-cleared-before, warm, and
cache-cleared-after controls. Offline multiprocessing is disabled to fix
admission order. This is a new serving workload, not a comparable numerator
against the original cold128-output-token benchmark. Native prefix-cache gains
must not be attributed to Mirage. No live server is reconfigured.

Generation stops naturally with a2048-token cap, reduced if needed to preserve
the32K combined ceiling. Qwen keeps original officialFP8 weights, FP32 recurrent
state, BF16 KV, MTPk4, medium thinking and temperature1/top-p.95/top-k20/seed42.
Calls retain actual prompt/cache/output counts, TTFT, preemptions, stop reasons,
top-five logprobs and four-position MTP counters. Six submitted large-model
sessions can exceed resident KV capacity; waiting/preemptions remain visible.

This is immutable conversation replay: generated replies do not replace the
original assistant messages in later recorded turns. It measures realistic
serving work, not closed-loop tool correctness. Different natural outputs mean
different generation work, so wall latency alone is not an equal-work speedup.
`inference_tool_readout.py` refuses missing/failed controls and reports generated
work separately from latency and output identity diagnostics.

Installed Qwen `MambaManager.find_longest_cache_hit` accepts but ignores
`drop_eagle_block`; the hybrid coordinator explicitly compensates for that
behavior. Upstream reports describe MTP/cache correctness and first-repeat
misses. The Qwen warm baseline is a bounded diagnostic, never a quality-approved
deployment. Primary sources: [v0.30 APC documentation](https://docs.vllm.ai/en/v0.30.0/features/automatic_prefix_caching/),
[cache correctness report](https://github.com/vllm-project/vllm/issues/53912), and
[retention/miss report](https://github.com/vllm-project/vllm/issues/53504).
Do not add only the finder block-drop patch while ignoring the coordinator's
margin rules, or enable finer cache checkpoints without validation.

Recent cold screens: E2B8192-token chunks have no useful fleet gain. Native31B
512-token chunks measure50.59/142.28/19.72 output tokens/s versus original
47.61/116.35/17.86, but fail the frozen output screen and have no full paired
quality qualification. Qwen512 chunks improve batches but regress long prompts;
nativeTP2/PP3 has the same tradeoff. Mirage's Qwen BF16 MTP fusion projection
passes operation checks but reaches only1.047x with cold weights, below the
preregistered1.1x model-admission threshold. None is promoted.

`inference_adk_31b_concurrency_canary.py` closes24 natural responses with no
qualified-B1 correct losses and stable repeats;18 are exact B1 and6 differ but
remain functionally correct. Its CPU audit passes. The subsequent
`inference_adk_31b_concurrency_screen.py` completes57 responses on six growing
histories with serial/two-request/serial controls. Raw times are96.612/69.859/
96.781seconds, but concurrent outputs/logprobs fail the frozen gate, including
two changed token sequences; serial repeats pass. No qualified gain or expensive
full-quality/final600s B2 followup. This is native scheduling, not Mirage.

`inference_adk_e2b_uni_canary.py` isolates the explicit native uni executor
within the failed eager42 policy. Seven CPU guards bind all other settings to
the actual failed control, and installed primary source confirms device offsets.
All six GPU replies remain identical to the failed mp control, including losses
on408 and85. This variant is rejected without a new fullquality attempt.

`inference_e2b_native_state.py` adds two read-only RPCs without overriding native
worker methods. `inference_e2b_state_control.py` replays only the original B6 plus
first three B1 calls on physicalGPU1, then observes loaded registered tensor
hashes/public settings/bounded CPU logical buffers. Eight controller and seven
state CPU cases, actual frozen-input/image import and1,174 closed private-cache
checks pass. A bounded9response control plus `inference_e2b_state_audit.py` CPU
closure are queued. Exact original response reproduction is required before
interpreting state; this is not complete GPU input tracing or a quality/speed
qualification. All prior API failures remain binding; no automatic GPU successor.

`mpk_staging/e2b/native_boundary_v31` reached the original compiled wrapper during
warm-up but failed before any response: the actual v2 runner lacks the legacy
`positions` field. Its terminal failure and independent closure are retained.
The bounded `native_boundary_v34` correction borrows original int64 position
arguments17/18 at the same generated launch boundaries, preserving native math
IR and six materialized MLP outputs on layers0/15. Nine CPU cases and nine actual
pinned-image source hashes pass. V34 then stopped during warm-up because Torch
omits `launcher.bin` when `store_cubin=False`; zero responses or Mirage steps
ran, and its failure is independently retained and closed. Exact
native335, actual weight/stream bindings and334 device replays remain required
before any numerical/model successor. Fused norm/RoPE inputs remain unavailable.
Run its stdlib tests with the same CPU environment and `python -B -m unittest
discover -s benchmarks/training_perf/mpk_staging/e2b/native_boundary_v34
-p 'test_*.py' -v`.

`mpk_staging/e2b/native_boundary_v37` corrects only that binary reader. It binds
the actual winning compile result to the launcher's globals and recovers static
post-load cache paths with the installed loader's hash/name rule. V36 was
withdrawn before launch after source review showed static loading clears its
binary path. Both actual Torch launcher builders and the actual Python static
load body pass CPU metadata fixtures, with seven rejected bindings and zero
CUDA calls; the C loader is a fixture. Four closure tests also pass. The bounded
GPU1 diagnostic preserved eleven image-source hashes and unchanged observer,
arithmetic, history, seeds, caps, native335 and334-replay gates. It passed warm-up
and completed nine responses, but target377 differs from frozen335 at token253.
Its independent failure closure and response comparison are retained; no native
snapshots or Mirage execution followed. Run
its four closure tests with the same command and the `native_boundary_v37`
directory. No automatic GPU successor or numerical/model/speed qualification.

`mpk_staging/e2b/native_boundary_v39` isolates observation allocations. Its
no-observer phase reproduces all nine V37 outputs exactly, including target377
instead of335; allocation-only never runs. Capture buffers/hooks are therefore
not necessary to reproduce that mismatch. The failure and comparison are
independently retained; they do not establish its cause.

`mpk_staging/e2b/native_worker_class_v40` reuses the earlier state-controller
flow without pre-request identity RPCs. Automatic and empty-subclass workers
both reproduce original335, with621 registered tensors identical between them
and to the older state control. Eight CPU guards and independent terminal
closure pass. Other batch outputs vary; this is not full-prefix, quality or
speed qualification. No automatic successor.

`mpk_staging/e2b/native_state_capture_v41` attaches the unchanged V37 observer,
binary reader, worker and eight-wrapper inventory to that state-controller
flow. Ten CPU guards preserve native request arithmetic and prevent export
before original335 passes. Actual334 device replays, final consumed position,
epoch1, six materialized BF16 boundaries and independent closure remain required.
The bounded nine-response GPU1 attempt completes but reproduces all nine V37/V39
responses, including target377; it exports no tensors. The failure and exact
comparison are retained. Removing the pre-request identity RPC did not resolve
the mismatch; no root cause or Mirage/model/quality/speed claim follows.

`mpk_staging/e2b/native_load_hook_v42` separates a forwarding native load override
from adding the original post-load compiler-cache import. Both controls pass
original335 and independent closure, with621 registered tensors identical.
Neither behavior alone reproduces the failed target in this controller flow.

`mpk_staging/e2b/native_private_pool_v43` moves the original25 observer buffers
into an owned private Torch pool. Twelve CPU guards pass. Its real nine-response
run reproduces original335, then rejects unfiltered count335/position446 versus
required334/445. No tensor export. The native worker and12 image-source hashes
remain pinned. This supports further capture diagnosis without proving causality.

`mpk_staging/e2b/native_position_copy_v44` compiles a position-gated observation
copy for all four widths on SM89/120, with14 CPU checks. Its real replay changes
the target417 and is rejected before export. That custom copy is not promoted.

`mpk_staging/e2b/native_previous_copy_v45` retains V43's original Torch copies,
adds private previous value/count/epoch/position storage and requires both real
current335/446 and previous334/445 records after original335 passes. Counters
are never decremented or relabelled. Fifteen CPU guards pass; its nine-response
GPU replay and independent closure both pass. Six finite real BF16 boundaries
retain334/445 plus the separately observed335/446, with621 original registered
tensors unchanged. Auto-sized KV blocks are171859 versus171880, supporting six
32K requests with unchanged configured memory policy/precision/sampling. The
tensor payload remains private on the artifact disk; retained metadata binds its
hash. No Mirage/model/quality/speed claim or automatic GPU successor.

A later independent comparison additionally verifies that all nine V45 control
prompts, token IDs, text and finish reasons exactly match the original retained
24-response control prefix. This clears the earlier missing native-prefix
prerequisite without changing or superseding the failed older audits.

The original V38/V46 absolute gate rejects the actual captured native GELU:
layer0 FP64 relative-L2 is.00161983 but maximum-error/RMS is.11795779, above the
unchanged.1 limit. Layer15 passes at.00151047/.03164065. Independent scalar
math and adjacent BF16 values confirm layer0's closest possible BF16 output
also has the.11795779 floor: one reference value70.1484375 rounds to70.0 with
reference RMS1.258395. Thus no BF16 candidate can pass that absolute cap
on this input, even with exact native bits. Both diagnostics and the failed gate
remain retained. Those versions stay unchanged; the later V51 policy is
declared separately below.

`mpk_staging/e2b/compiled_gelu_reader_v46` binds that independently closed V45
format and its external activation hash. Seven CPU regressions pass; GPU
operation and numerical comparison functions remain AST-identical to V38.
Both the host and actual pinned-image entry reject the known native FP64 floor
before GPU admission. No threshold changed and no operation was admitted.

`mpk_staging/e2b/api_state_v49` reuses the original six-response native API
observation control after the exact nine-prefix bridge passes. Sixteen CPU
identity/source/cleanup guards, full contract/cache checks, normalization and
actual host-interpreter imports pass. V47's CPU import-path failure and V48's
queue-layout/host-interpreter failures are retained; neither launched a model.
The maintained `inference_adk_e2b_native_api_state.py` entry binds actual frozen
controllers to repository snapshots and the wrapper cleans only its labelled
container. The V49 run produces six replies with verified original GPU/rank
routing and zero preemptions. Independent grading finds6/6 numerically correct,
including85, but only3/6 match the retained API outputs; the state-export guard
correctly stops. All raw replies, original failures and source snapshots remain
retained. This does not establish a cause, a serving fix, full quality or speed.
V49 admits no automatic GPU successor and changes no numerical rule.

`mpk_staging/e2b/compiled_gelu_rounding_v51` implements the subsequent
paper-guided policy review. Mirage's published section5.2 separates mathematical
equivalence and floating-point stability; it supplies no universal.1 outlier
limit or bitwise-equality requirement. Our declared operation policy retains
exact native BF16 bits and raw FP64 relative-L2 <=.01, but subtracts each
element's minimum possible BF16 representation error before applying the.1
maximum-excess/RMS limit. Raw errors and the original failed absolute gate stay
reported. This floor formula is our derivation, not a rule quoted from Mirage.
Nine CPU cases pass, including rejection of wrong native fixtures and changed
bits; native preflight passes in the actual pinned image. Layer0 rounding
excess/RMS is9.4731e-8 and layer15 is zero. GPU operation/capture-reader ASTs
remain identical to V46. The bounded GPU diagnostic and independent scalar
FP64 audit now pass: both tasks execute, and all18,432 output BF16 elements
exactly match native. The run closes in13.49seconds; this is no operation-speed
measurement. Raw trace, generated CUDA, logs, source pins and26 evidence files
are retained in `e2b_compiled_gelu_rounding_v51`; tensors and the launcher binary
remain hash-bound on the artifact disk. No model, quality or ten-minute
performance qualification follows from these two operation checks.

`mpk_staging/e2b/model_gelu_v52` connects that verified mode10 callback to all35
MLP layers. Two CPU integration checks preserve the909-node model and15-owner/
20-reader cache topology. V52's full graph generation succeeds, then its audit
fails on a legitimate negative lookup template parameter before nvcc. That
failure remains sealed. `model_gelu_compile_v54` corrects only the signed
parameter parser and closes the complete20,167-task/845-event graph on SM89 and
SM120, with fast math removed by the actual runtime builder. Both complete
workers compile with zero reported spills and100,560 shared bytes, below the
101,376-byte limit. Independent generated-source/graph/resource auditing passes.
These are symbolic bindings and must never execute as model inference.

`mpk_staging/e2b/native_prefill_export_v55` repairs the pending native-prefill
handoff using the pinned V2 runner's host `model_state.prepare_attn` return.
FULL CUDA graph replay bypasses the old attention Python hook, while the host
preparer runs before replay. The adapter retains metadata references and copies
KV only in the completed-request export RPC, using each actual layer cache and
physical block table. It restores the preparer on success/failure and rejects
missing or ambiguous request rows. Five CPU method tests and actual-image import
pass; no native cache values or full GPU model step are qualified yet. It binds
V45's independently closed native metadata. Full-step logits/token correctness,
resident progression, serving quality and final matched600s measurements remain.

`mpk_staging/e2b/full_step_v56` through`v59` carry the actual live-model integration.
V56 stops on three historical B6 text differences while all three B1 responses,
621 tensor bytes and six captured activation buffers match. V57 reproduces all
nine responses, then fails on legitimate native suppression=None. V58 fixes that
handling with seven CPU cases but its old fixed335 capture gate rejects a fresh
native target. All failures/partial evidence remain retained.

V59 uses the stock native worker and a fresh reference from the same process,
preserving the original inputs/precision/caps/seeds and requiring all621 loaded
tensor bytes. It reuses V51 operation evidence instead of another fixed334/445
recapture. Native cap2/cap1 prefixes match; all15 exported K/V owners are finite
and exactly equal their original physical native pages. The full model produces
nine matching next-token predictions. Canonical generated graph and raw/CSV/
Perfetto task coverage match the20,167-entry complete graph. The original strict
timestamp audit fails because its first host bound includes export and exceeds
the32-bit wrap interval; separate coverage evidence does not qualify GPU time.

The bounded debug wall screen averages27.57ms/step versus the fresh native
response's3.97ms mean: a6.94x slowdown heuristic, so it stops before expensive
continuation. Eight timed candidate steps exclude the first trace export but
retain profiling and per-step metadata checks; these are not matched final
performance windows. An unchanged checker run on actual512-binding metadata
takes8.20ms median on CPU, excluding tensor inspection and all GPU work. Next
work must separate GPU execution from debug/export/validation costs. First-step
logits differ from native BF16 by relative-L2.0091911/max-error-RMS.0363442;
this is not an independent ideal-FP64 model reference. Full quality, resident
progression/serving and final matched600s comparison remain unqualified.

`mpk_staging/e2b/full_step_v60` retains every per-token tensor/storage check but
replaces quadratic overlap comparisons with a sorted interval scan. Twelve CPU
cases pass, including1,500 comparisons against the original predicate and
launch/export ordering and failure restoration. On the actual512-binding
metadata, the scan takes0.983ms median versus8.304ms for unchangedV59; this
excludes tensor inspection/GPU work and establishes no model speed gain.
The wrapper retains compiled GPU profiling and defers original CSV/Perfetto
export until after launch/stream synchronization and raw-buffer retention.
Host upper bounds therefore exclude export. Arithmetic, full graph,64-worker
geometry, native controls, caps and the early-stop guard remain unchanged.
Host and pinned-image entry checks pass. The terminal diagnostic matches nine
native predictions and the strict complete-model raw/CSV/Perfetto trace audit
passes. First profiled event span is15.20ms; eight subsequent steps average
20.86ms debug wall and15.53ms host launch/synchronization upper bound. The
conservative slowdown guard stops further execution. These diagnostic intervals
include GPU profiling and are not the final matched ten-minute comparison.

`mpk_staging/e2b/full_step_v61` tests160workers/32local schedulers with the same
arithmetic and controls. Actual admitted device properties confirm170 SMs and
168 requested worker/scheduler blocks. Twelve CPU checks and pinned-image entry
pass. All nine historical native outputs reproduce;621 original tensor bytes
and15 native KV copies remain exact. Nine model predictions match and the strict
complete-model trace passes. Debug wall averages20.78ms and launch/sync15.43ms,
with15.10ms first profiled event span: no meaningful geometry gain is established.
The early slowdown guard again stops. Both complete failure/trace/source receipts
are retained. Attention still uses serial two-pass per-position block reductions;
its synchronization is the next concrete optimization target. Full-model quality,
resident serving and final600s metrics remain unqualified.

`mpk_staging/e2b/compiled_gelu_v38` prepares the two-operation real-input screen.
Four numerical/admission CPU cases pass, including rejection of native-bit
differences within FP64 tolerance and rejection of matching native bits outside
that tolerance. Actual Torch attachment retains all four CPU fixture owners and
emits both tasks; complete SM120 host bindings compile with no CUDA calls. Those
CPU-address bindings cannot execute. The screen remains unadmitted because the
required original335 capture failed. Actual native-BF16/FP64 comparison and a
paired two-task GPU trace remain open.

`mpk_staging/e2b/compiled_gelu_v32` prepares a separate mode10 after all eight
original emitted native wrappers show FP32 GELU through the up multiplication;
their IR comments still describe a BF16 intermediate. Existing mode6 remains
intact. Five CPU source/representation/API tests and actual pinned-image callback
compilation on SM89/SM120 pass. Its isolated runtime33 now enforces no fast math,
links the actual registrar, generates both real operations and compiles the whole
persistent worker on both architectures. Two further CPU compiler-policy checks
and exact resource audits pass. No GPU execution is admitted; actual native335
capture and unchanged native-BF16/FP64 gates remain required.

`inference_adk_qat_global_vo_compile.py` is a GPU-hidden compilation gate for
the isolated `global_attention_split_source_v570` hypothesis. Run its four CPU
admission/cleanup regressions with `python -m unittest discover -s
benchmarks/training_perf -p test_inference_adk_qat_global_vo_compile.py -v`.
The queued CPU job compiles explicit SM89/SM120 targets and checks shared-memory
fit; it loads no CUDA module and supplies no numerical or performance evidence.
`inference_adk_qat_global_vo_probe.py --cpu-controls` checks inversion of the
original near32K FP64 worker. Its separate queued GPU0/GPU2 operation manifests
retain native/M32 controls and all original numerical limits; they add full
finite/own graph-eager word checks and do not qualify serving or task quality.
`inference_adk_qat_global_vo_closure.py` retains both attempts and independently
recomputes their original near32K FP64 errors and timing medians. Its prepared
final V581 CPU manifest must wait for both GPU receipts. Seven regressions run with
`python -m unittest discover -s benchmarks/training_perf -p
test_inference_adk_qat_global_vo_closure.py -v`; the speed gate compares with M32.
