# Six-GPU RL notebook adaptations

The requested comparison has five entries: Unsloth Gemma4 E2B, GPT-OSS20B,
Llama3.2 3B, the local Gemma4 E2B, and the local Gemma4 31B QAT W4A16.
The three supplied notebooks were downloaded before implementation, at
`unslothai/notebooks@26a618143bb36ecb36050b1bcb38b602b64a2ee5`, into
`/alex/gemma_swe_artifacts/rl_baselines_20261013/upstream/`. The original
notebooks, extracted code, license and SHA256 manifest remain there.

These are **adaptations**, since the official notebooks use different datasets,
context lengths, ranks, generation engines and objectives. Every entry here
uses GRPO, rank32, a32768-token combined limit and the same two retained
LongBench-v2 document questions. Document middles are cropped independently
with each tokenizer to real30720–31488-token prompts. Questions/options remain
complete, no filler or padding establishes32K work, and gold answers are used
only by the reward function. This is a throughput training slice, not an
official LongBench accuracy evaluation.

Small/checkpoint replicas use six-rank DDP and the installed Unsloth/TRL runtime.
Each process sees its assigned GPU, retaining global ranks0–5. This avoids five
extra CUDA contexts on each card. LoRA initialization is identical across
ranks; independent rollout streams use seed3407+global rank.
Generation is sequentially microbatched within each rank to bound32K KV memory;
all sampled completions remain in their original two-response groups.
Gemma E2B's frozen untied per-layer embedding table is placed on host RAM
using the installed Unsloth lookup hooks. The tied output head and every LoRA
tensor stay on CUDA. A represented-row exact check precedes the run; Trainer
placement preserves the host table and DDP ignores its frozen parameter.
GPT-OSS retains its checkpoint quantization/Unsloth4bit loader, embedding
offload and low reasoning effort. Its frozen untied input embedding is placed
on host RAM with the same represented-row check; its output head stays on CUDA.
Its installed eager inference allocates a
117GiB attention buffer at this context, so its query axis is tiled into32-token
pieces. The original sinks, KV ordering, masks and native flex-attention learner
remain in use. CPU/per-GPU inference gates compare represented BF16 operands
with FP64 under a predeclared.02 relative-L2 limit for causal, sliding and cache
prefix masks. No inference backward is introduced. Native dense inference
mask values stay on host RAM, transferring only the current query tile
to CUDA. Exact CPU/native mask gates cover causal, sliding, cached offsets and
left/right padding. Its native sliding-cache tails use the same exact-value
compaction as the QAT path; neither change alters the native flex learner.
GPT-OSS inference retains
the original full router calculation and uses512-token expert chunks.
The full router preserves near-tied top-k choices; actual first-layer
expert arithmetic is checked against FP64 with a predeclared.03 relative-L2
limit. Chunked versus native output must satisfy.02 and router output.005.
The learner keeps the full native router calculation, then checkpoints
512-token expert chunks and uses saved-tensor hooks around model
forward calls for saved activations. Hooks end before the native GRPO loss's
`torch.func` transform, which rejects active saved-tensor hooks. Before training,
actual first-layer inputs, weights and incoming
BF16 gradients are compared against native execution and an FP64 reference.
The gate covers the input VJP and every expert LoRA factor, using a nonzero-B
probe to exercise A/B derivatives, followed by an exact restore of seeded B.
Predeclared relative-L2 limits are.03 against FP64 and.02 against native.
The native attention output projection also checkpoints1024-token learner
chunks after a long-run full-output allocation failed. Its actual represented
forward/input/A/B VJPs use the same predeclared.03/.02 FP64/native gates, with
a nonzero-B probe followed by exact seeded-state restoration. Inference calls
delegate to the original projection.
The reference uses represented BF16 factors, selected routing indices/scores
and a softmax VJP at the represented router logits. Loss/optimizer are unchanged.
Frozen expert biases and LoRA accumulation are added in512-row pieces to the
existing GEMM output, avoiding full repeated bias and scaled-delta buffers.
LoRA multiplication and addition retain their original BF16 rounding order.
Actual represented inputs
must match native forward/backward exactly; FP64 forward relative-L2 must be
at most.02 and bias input VJPs must equal the represented incoming gradient.
LoRA accumulation VJPs must match native exactly and FP64 within.01 relative-L2.
Expert GEMMs and adapter targets remain unchanged.
Llama uses the
public Unsloth mirror because the supplied Meta repository is access-gated;
its pinned revision and loader provenance are retained. The31B QAT entry uses
the repository's original rank32 q/v factory25 with six-rank FSDP, native
W4 forwards/BF16 VJPs and AdamW. Its generation adapter enables native KV caches.
Before loading the31B model, each rank compares native and routed generation
attention against FP64 for causal, masked-tail and cached-prefix inputs with
the actual32-query-head geometry: D512/4KV for global attention and D256/16KV
for local attention. Generation uses512-query tiles and groups of8 query heads
to bound temporary repeated KV storage. Native1024-token projection/norm
chunks write into one inference output buffer, avoiding a duplicate full
concatenation allocation. Gates require exact represented output equality
on actual inputs; the learner still delegates to the original methods.
Norm output allocation retains the original release of the current layer's
packed GPU weight cache. A placement wrapper that omitted that release was
withdrawn during warmup; its logs and receipt remain retained.
Native sliding-cache tails are copied only when their backing storage exceeds
twice the retained tensor size. The full tensors returned to current attention
stay unchanged; exact value checks prevent retaining full32K backing storage
through small sliding-window views.
Frozen K projections use1024-token inference tiles to avoid a full32K fused
Q/K/V temporary. The first native and tiled full-prefill outputs for each
projection shape are compared, with evenly spaced represented rows checked
against FP64 using the actual frozen BF16 weight. Forward relative-L2 limits
are.02 against FP64 and.01 against native; the learner retains its original
forward/backward. Retained gate inputs include boundary rows and weight values.
Native rotary chunks also write into a preallocated inference output buffer;
represented-value gates require exact equality, and gradient-enabled calls
keep the original rotary binding.
Only independent query-norm and query-rotary allocations are retired and reused
in inference. Actual clone-input gates require exact native values; K/V aliases
stay untouched and gradient-enabled calls retain the original methods.
The predeclared
relative-L2 limit is.02; its retained learner attention backend is unchanged.
This entry uses the existing host benchmark environment for vLLM/Marlin;
its allocator uses `expandable_segments:True` to avoid fragmented full-prefill
output allocations, without changing tensor arithmetic.
the other entries use the copied read-only Unsloth container environment.
Adapter target sets and optimizers therefore differ and must be reported.

Each bounded job performs one full warmup update, then measures a common
900-second wall interval covering rollouts, rewards, policy evaluation,
learner backward, optimizer, communication and waits. It finishes its current
cycle before export; the readout clips to exactly900 seconds. Retain and report
zero-variance groups separately from nonzero parameter updates. A failed or
timed-out run does not produce a qualified900-second comparison.
At least one complete post-warmup optimizer cycle must end inside that window;
an inference-only partial cycle cannot establish complete-cycle GRPO throughput.
The QAT worker separates a successful finite training/export run from this
throughput qualification. `qat_readout.py --hardware-window-only LABEL` can save
an explicitly marked partial-cycle900-second hardware window when a full update
takes longer. It retains every closed-run, source, numerical, power and byte
counter check, reports phase coverage and completed updates, and cannot add an
unqualified entry to the accepted five-model comparison. Default readouts still
require a cycle whose start and end both lie inside the window on all six ranks.
For power, `--energy-counter` uses the recorded NVML cumulative millijoule
counter, requiring monotonic readings and at most1-second interpolation brackets
at every minute boundary. Differences retain hardware energy across interior
polling gaps; those gaps remain reported. The default sampled-power integration
still rejects any interval above1 second. Counter finalization and bandwidth
coverage checks are identical for both power methods.
Checkpoint export is retained; a separate fresh-process restore and held-out
quality qualification are outside this throughput measurement.

MFU uses declared architecture estimates, selected MoE experts, actual token
lengths, frozen-base input VJPs and the aggregate dense-BF16 capacity of GPUs0–5.
Gemma4's optional K/V sharing removes V projections only in global attention;
local attention retains both projections.
Frozen weight gradients, padding and checkpoint recomputation receive no useful
FLOP credit. Estimates are not hardware FLOP counts or a quality qualification.
Passive CUPTI DRAM/PCIe byte counters and NVML board energy/power cover the same
interval. Device-wide counters include desktop graphics. Memory-busy and
GPU-busy percentages are not substituted for bandwidth or MFU.
Per-update finite checks, parameter-delta auditing and retained learner inputs
are inside the measured cycle; their costs are included in the baseline.
The private collector copy fixes validation of already discarded sample0:
the SDK converts its stored zero start timestamp to the current time on
requery. Accepted samples retain strict timestamp/byte/image/overflow checks.
The original collector and failed captures remain intact. Qualify the copy
with the bounded six-device probe before900-second runs.
Counter version3 also admits later CUDA children only through verified
parentage to initial compute owners, with process start times checked to
reject reused PIDs. Graphics ancestry grants no compute ownership. Its GPU
qualification creates a CUDA child after the initial PID inventory freezes;
unrelated compute owners still abort capture.

All downloaded inputs, immutable source snapshots, caches and outputs are on
`/alex`. The existing runtime is mounted read-only; no shared installation or
other worker source is changed. Jobs enter the canonical exclusive GPU queue.
GPUs0–5 actually compute; GPU6 is excluded. Each job is bounded to3600 worker
seconds,24 CPU threads and192GiB host RAM. No competing GPU job is stopped.
Host QAT ownership/RSS checks follow descendants because torchrun ranks start
in separate sessions. Parent-death bindings prevent orphaned training ranks.
The31B cache/sharded generation path requires actual GPU update qualification.
Its private prepared-weight cache retains at most16,535,715,840 bytes on CPU
per rank across generation layers, while the native GPU cache still holds one
layer. That host cache is released before the learner saves checkpoint inputs;
the learner uses the original one-layer CPU/GPU cache policy.
Native preparation, checkpoint stat validation and W4 kernel arithmetic are
unchanged. Completed prefill hidden states are released before the next decode
call. These cache/placement changes require actual complete-cycle qualification.
Its worker retains low-frequency prefill/decode progress. Timeout stack dumping
was removed after repeated CPython3.12.2 faults midway through invalid-frame
dumps, matching the upstream faulthandler trampoline-frame issue123967. Retained
watchdog logs and failed receipts remain available; the shared runtime is unchanged.

The optional31B `--qat-actor-inference` route uses an inference replica of the
native factory with meta placeholders for frozen dense base operands. Native
W4 kernels read those operands from the original packed checkpoint. Norms,
buffers and rank32 LoRA factors are materialized from the current FSDP learner;
a same-input native/replica output gate precedes full warmup. Each rank retains
its original G2 groups and stochastic stream. Replicas stop at native EOS and
synchronize before the unchanged six-rank learner.
Prepared CPU weight bytes are snapshotted once, then mapped during generation
with every tensor hash checked on reload. The mapping is released before the
learner stores activations. Decode alone may pin a fixed prefix of original
prepared GPU weights, capped at4GiB and leaving5GiB free for native scratch,
cache growth and allocator reservations; prefill
and learner retain the original one-layer GPU cache. This candidate requires
actual six-GPU/full-cycle qualification before it establishes a baseline.
This replica route uses the standard CUDA allocator after expandable-segment
mapping failures in retained pilots. The original FSDP generation recipe keeps
its previously declared allocator.
The replica worker/collective bound is7140s (queue7200s), allowing long independent
responses and their synchronization before the required900s measurement and
cycle tail. The default600s NCCL barrier timeout terminated a retained pilot
while slower ranks were still generating; no completed measurement was claimed.
Learner attention retains factory25's native1024-query tiles, FP32 kernel,
head groups and masks. Its additive mask uses a column-aligned backing allocation
with an unchanged logical shape, fixing efficient-attention backward rejection
of completion lengths that are not multiples of four. No token padding is added.
Before model load, native/aligned forward and Q/K/V VJPs must pass represented
BF16/FP64 gates (.02 relative L2) for global/local geometries. Native backward
is compared on supported aligned lengths; irregular-length native forward must
match exactly and candidate gradients must pass FP64. The learner's
outer saved activations use pageable CPU RAM; projection/norm arithmetic, loss
and optimizer remain native. Each generated group is retained before learner
entry, with forward/logprob/backward progress, so failures preserve inputs.
Pageable activation offload preserves the additive mask's aligned strides,
including broadcast head dimensions, on both CPU packing and CUDA unpacking.
The attention gates include this roundtrip. `--qat-attention-probe` runs only
those six-GPU gates before model loading, bounded to90 seconds.
The complete custom attention backend is also checked against FP64, including
its no-grad forward and streamed Q/K/V backward. A retained129-row probe exposed
an incorrect final forward row in the installed efficient kernel's no-grad path.
The private binding requests its gradient-capable forward and discards that
internal graph; represented forward values and native backward formulas remain
checked against FP64. Backward uses two query heads per block instead of four
to reduce the repeated FP32 KV allocations that exhausted24GB cards. Both head
sizes are compared to FP64 under the original.02 limit before full model work.
Saved tensors for the immediately consumed internal SDPA graph stay as GPU
views. Offloading those views expanded repeated KV storage and copied it back
while original GPU operands remained live. Outer decoder activations still
use pageable CPU offload. The full-backend gates include this lifetime rule.
The optional `--qat-gpu-kv` learner accumulates one KV head at a time on GPU
in FP32, preserving each element's descending query/head addition order.
Completed heads are converted once to the original BF16 dtype and stored on CPU.
This avoids per-query-block KV transfers and full16-head GPU accumulator buffers.
The full-backend forward and all input VJPs must pass FP64 gates before model load.
It releases the native packed cache before backward and retains per-layer progress.
Its learner uses expandable allocations to avoid fragmentation during native norm
concatenation; an inference replica retains the standard allocator during decode.
The optional `--qat-async-weights` decode stages original prepared CPU tensors in
pinned memory, with at most three layers pending and unchanged CUDA arithmetic.
It requires the cached-decode represented-output equality gate and preserves the
original prepared CPU cache. All events complete at the model-call boundary.
`--qat-bf16-attention` keeps the represented BF16 Q/K/V operands in the efficient
SDPA kernel, with an aligned BF16 additive mask; the output and all Q/K/V VJPs
must satisfy the unchanged.02 relative-L2 FP64 limit on every GPU. The corrected
FP32 path remains the native numerical control. Masks, LoRA, loss and optimizer
remain fixed. This optional precision candidate requires full-cycle measurement;
operation gates alone do not establish throughput or held-out quality.
Throughput qualification requires a finite complete post-warmup optimizer cycle
whose start and end both lie in the900-second window. Zero-advantage groups may
complete that pipeline without new gradients; their counts and parameter deltas
remain separate, and they do not establish a learning-quality result.
The optional `--qat-cpu-shards` route uses native FSDP CPUOffloadPolicy for
sharded learner tensors, keeping the tied embedding on GPU. It retains CUDA
single-tensor AdamW on local LoRA mirrors; clipping runs on CUDA DTensor gradients
before copying updated parameter bytes back to their CPU shards. Three represented
BF16 optimizer steps must match native CUDA parameters exactly and satisfy the
FP64 tolerance before model loading. Its declared host guard is207GiB, with208GiB
reserved in the queue after the earlier180GiB guard was exceeded. Frozen shard
placement frees about9.7GB per GPU for quantized inference cache. Decode may retain
at most16GiB of original prepared weights while leaving3GiB headroom. Full-cycle
memory, timing and optimizer qualification remain mandatory.
Pinned per-layer asynchronous staging was withdrawn after a matched111-token
rollout took461s versus330s in the retained control. Its failed screen and exact
cached-decode parity gate remain retained; it is not an accepted optimization.
`--qat-replay-job LABEL` performs one bounded diagnostic learner update on
the six retained initial-model groups with the original seed7 adapters,
rewards and behavior probabilities. It avoids generation while investigating
learner failures; it does not start counters or qualify a performance baseline.
The optional `--qat-fused-decode` route reuses identical native fused Q/K/V
and gate/up projection results within a single-token inference call. It retains
native projection values and output slices, validates checkpoint identity on
cache hits, and clears its one-entry cache at every model-call boundary.
Prefill and learner calls delegate to the original projection. A native/replica
cached-decode represented-output equality gate is required on all six GPUs.

CPU checks:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -m pytest benchmarks/training_perf/test_rl_baselines.py
```

Prepare and admit a completed download:

```sh
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/rl_baselines/prepare.py llama3-2-3b --version v1
uv run --no-project --python benchmarks/.venv/bin/python python benchmarks/training_perf/gpu_queue.py enqueue /alex/gemma_swe_artifacts/rl_baselines_20261013/rl-baseline-llama3-2-3b-32k-r32-900s-v1/queue.json
```

`campaign.py` coordinates this one comparison locally: wait for the closed
collector proof, freeze recipes, submit isolated jobs to the existing queue,
then generate curves from successful closed evidence. `readout.py` writes
per-minute/per-GPU FLOP estimates, actual DRAM/PCIe bytes, power/energy, rollout
throughput and useful updates, plus separate per-GPU plots for each model.
The aggregate figure includes actual completed optimizer updates per minute;
new-gradient-driven updates and zero-advantage learner parts remain separate.
Adam momentum or weight decay can move parameters even with zero new gradients.
Trainer aggregate step-rate logs after callback
early stopping can reflect the configured100000-step budget; use actual closed
updates/common-window time from the readout.

Resume an existing manifest without repeating accepted controls:

```sh
UV_CACHE_DIR=/alex/gemma_swe_artifacts/rl_baselines_20261013/plot-dependency-cache MPLCONFIGDIR=/alex/gemma_swe_artifacts/rl_baselines_20261013/plot-cache uv run --no-project --python benchmarks/.venv/bin/python --with matplotlib python benchmarks/training_perf/rl_baselines/campaign.py --resume --jobs-file /alex/gemma_swe_artifacts/rl_baselines_20261013/campaign-v24-jobs.json
```

The plotting dependency is isolated from the shared training environment.
Individual accepted runs have `<model>-curve.json` and `<model>-per-gpu.png`.
Inspect the campaign readout's failures and remaining jobs before treating
`baseline-curves.png` as a complete five-entry comparison.

For the E2B optimization comparison, prepare `our-e2b` with
`--e2b-local-window --version local-window-v2`. This keeps the original512-token
sliding mask and uses512-query SDPA tiles with only the relevant KV rows, for
both forward and autograd. Global attention, LoRA, GRPO, dataset, optimizer and
MFU accounting remain unchanged. CPU tests cover boolean/additive masks,
padding, cached offsets and all input VJPs. Each actual GPU must pass the
represented-BF16/FP64 forward and Q/K/V gradient gates (.02 relative L2) before
warmup and the complete900-second measurement. Accepted controls are retained.
The gate also times a native and tiled31488-token forward on the same operands,
checks every output against native and selected boundary rows against FP64.
This single-operation screen is separate from whole-cycle training performance.
Add `--e2b-batched-generation --version local-window-batch2-v3` to generate
the original two responses together on each rank. Group size and the learner
microbatches remain unchanged. Useful token/FLOP counts stop at each response's
native EOS; padding for a finished batch member receives no useful FLOP credit.
The actual batch-two window forward and Q/K/V VJPs also require FP64 gates.

GPT's saved-tensor hooks cover model forward calls only and copy activations
to pageable CPU RAM. Registered CUDA parameter/buffer storages, including
their transposed views, stay resident. This bounds host copies without changing
the represented model arithmetic; hooks end before the GRPO loss transform.
The previous full `save_on_cpu(pin_memory=True)` attempt exceeded the160GiB
container limit. Offloaded and resident-parameter byte counts are retained.
GPT's inner expert/projection chunks call the saved pristine PyTorch
nonreentrant checkpoint function with pageable saved inputs. Unsloth replaces
the global checkpoint with a model/runtime-specific offload wrapper; the actual
DDP audit reports `_nonre_checkpoint`. Inner chunks must keep their explicit
memory policy. Original outer model checkpoints remain in place. The CPU
regression reproduces a global replacement, and
the worker records actual host checkpoint-buffer counts/bytes and RSS.

After both optimization runs close successfully, keep controls intact and build
the comparison with `optimization_readout.py --gpt JOB_LABEL --e2b JOB_LABELS`.
Use the isolated matplotlib/cache environment from the resume command above.
This readout refuses failed receipts, open/missing ranks, mismatched windows,
missing numerical gates and incomplete hardware coverage. It writes separate
variant reports and `optimization-comparison-v1.{json,csv,png}` on `/alex`.

The private counter host now bounds captures to960s, allowing60s for startup
and edges around the required900s ROI. Finalization is independent of the RL
cycle tail. The binary's bit-exact timestamp/image/metric checks remain intact.
GPT v22 finished all six training ranks and export successfully, but its whole
capture failed after the ROI when two stopped-object timestamp mappings changed
by nanoseconds. Its failed receipt remains retained. GPT v23 repeats exactly
the v22 training source with only the private host lifetime changed; its lineage
and source comparisons are archived. It still requires a fully successful
controller/collector receipt before a qualified readout.
The v23 repeat exceeded its160GiB container limit. V24 reuses the v22 model/math
source, releases completed CPU audit snapshots after recording delta/finite
checks, and uses a180GiB container within the existing192GiB queue reservation.
This changes storage lifetime and the resource bound, preserving the objective,
model arithmetic, context, adapter rank and dataset.

Qualified results from this optimization pass are archived in
`/alex/gemma_swe_artifacts/rl_baselines_20261013/optimization-comparison-v1.json`
and its CSV/PNG. GPT v24 has a successful controller receipt, all six closed
training ranks and finalized strict counters:3.5388% estimated MFU,
3713.39GB/s summed DRAM and2225.39W summed board power. The E2B local-window v2
run reached6.1741% versus4.5525% for its retained control (+35.62%), with eight
completed optimizer updates versus six. Average learner phases fell from35.10s
to18.55s. The batch-two E2B attempt failed before measurement and is unqualified.
The unselected GPT local-KV crop proposal is retained under `proposals/` on
`/alex`, with CPU-only evidence; the current inference code matches qualified
v24. The original five-entry campaign still lacks a qualified31B QAT baseline.

The31B v54 run subsequently completed warmup, post-warmup GRPO, AdamW and
export on all six GPUs. Its common900-second hardware window is archived as
`our-31b-qat-partial-cycle-{averages,curve}.json`, aggregate/per-GPU PNGs and
the per-minute/per-GPU CSV under the same `/alex` artifact root. Estimated MFU
was5.3219%, summed DRAM723.109GB/s and energy-derived summed board power1486.825W.
The post-warmup update took24.3minutes, leaving zero complete optimizer cycles
inside900s; these measurements remain excluded from the accepted full-cycle
comparison. Groups had zero advantages and no parameter movement. Sparse power
polls had1.2–8.3s gaps; the retained cumulative energy counters were monotonic,
and every minute boundary bracket was below0.5s. Strict byte finalization and
coverage passed on all six GPUs. `baseline-measurement-index-v1.json` links the
retained controls, optimized E2B results and this partial31B measurement.
