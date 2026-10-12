# Six-recipe bottleneck research, 12 October 2026

Scope: CPU-only inspection and primary-source research for 3×RTX 5090 (SM120) plus 3×RTX 4090 (SM89), PCIe workstation. No GPU work, package changes, running-source edits, services or admissions were performed. This report proposes discriminating experiments; it does not qualify a performance improvement or an MFU milestone.

The next optimization should follow the measured workload bottleneck. Large native vLLM already uses FULL CUDA graphs, and its measured durable receipt work is larger than its model forward interval. Small SFT has a large local-attention opportunity, but the full-training gradient divergence must be located before the faster operation can be retained. Native GRPO still needs score-qualified genuine updates; throughput from rewardless cycles cannot substitute for this.

## Retained evidence and limits

| Evidence | Measurement and interpretation |
| --- | --- |
| `PLAN.md`, updated 18:12 IST | Small SFT: 17 genuine updates/607.237s, useful MFU 6.451%; later shared-600s bounds 6.309–6.529%. Large SFT: shared-600s bounds 12.131–12.249%, with some one-minute upper bounds below 10%. Thus even the first six-recipe milestone remains incomplete. |
| `baseline32k-vllm-head-gap-actual-readout-v3.json` | 32 M2 decode batches, each two rows, **FULL graph in every batch**. Forward median 12.9174ms; vocabulary head 1.6732ms; sampler 0.3176ms; adjacent forward-stream gap median 35.4022ms. Six boards were reserved; only GPU0 loaded the model. |
| Same vLLM receipt | Three receipt classes have **disjoint measured wall means 10.3191, 10.4721, 10.3403ms/batch**, total 31.1315ms. These scopes include JSON/open/write/flush/fsync; they do not isolate fsync. Raw D2H totals 0.3096ms/batch and raw-logit CPU hashes 0.8670ms/batch. Nested timings must not be summed. |
| Same vLLM receipt | Whole original HTTP pair: 492 natural output tokens/14.3190s, 34.3599 output tok/s, all 1,476 raw/current/worker receipt joins pass. The observer excludes prefill and is unqualified for overhead, bandwidth, power, 600s or complete GRPO. Different natural token trajectories are not matched performance comparisons. |
| Small SFT retained profile described in `PLAN.md` | Local attention 21.670s and global attention 6.748s in 35.381s device-kernel union. Historical 8,166-token local-window operation: 247.198→19.729ms. Actual 32K pilot ran roughly 15s/update but failed raw-gradient/moment/parameter checks, raw-gradient relative L2 up to 0.719. A later same-input layer33 32K operation agrees for original/default-window/one-split-window FW/VJPs. This does not locate the full-training failure. |
| Large SFT retained profile and pilot | Approximately 181s backward +44s forward/update, gradient synchronization ~15ms. Fused global dK/dV operation 20.649→5.189ms; actual pilot 226.149→215.563s/update (provisional 1.0491× throughput), state/moment checks failed. |
| Native small GRPO #47 `requests_7328` | Six serial collection phases cost 963.132s, ~89% of the whole job. Includes generation, tools and grading, not pure inference. Original actor already allows six concurrent sequences. Later #49 `fastapi_11355` completes 899.678s with zero rewards, zero Adam updates and actual-q max error 0.81368 >0.1. |
| Current peer evidence in `PLAN.md`/history | Fresh remote-memory correctness passed shard edges 0–1, 0–5, 1–5 and 3–4, diagnostic rates 26.26–28.09GB/s. Historical boot all30 directions and NCCL controls are retained separately. Synthetic peer rates are neither training bandwidth nor a physical ceiling. Actual new sharded training routes remain unprofiled. |

The current nominal all-six reference is 1124.1TF/s dense BF16/FP32-accumulation and 8400GB/s DRAM. Exposed Gen4×16 encoding reference is 31.507692GB/s per card per direction. New inference and GRPO measurements must declare the denominator and allocated devices; selecting a loaded GPU instead of all reserved GPUs after seeing results would invalidate comparisons. Useful FLOPs exclude padding, packing, recomputation and communication. These references come from retained project accounting, not a fresh hardware inventory in this report.

Local evidence SHA256 at inspection:

```text
PLAN.md 174d1edd62e33f53c1d3965f427966555c11cf1dc6855e5958f878da0d880bb9
EXPERIMENT_HISTORY.md 8b7d076146f6e12b400670e0c6463c3bfff145305c603eda86eadf69ab313a65
baseline32k-vllm-head-gap-actual-readout-v3.json 43021ccdb7e3217c7be65c55650f50e22425b040ad437ee562e6805ac1c11b40
baseline32k-vllm-head-gap-observer-v1.py 95aa58a01cfc33cacb3d0bbe6c68e98d5223c62eb066a6280292eabb014fdb22
```

## Ranked hypotheses

### 1. Reduce the durable receipt critical path while preserving acknowledgement semantics

**Coverage:** first large native vLLM; transfer only after measuring the same path in small vLLM and native GRPO actors. **Confidence:** high that this is the largest measured decode wall scope, medium that it lies wholly on the removable critical path. **Effort:** low for attribution/storage placement, medium for asynchronous receipt scheduling. **Risk:** low for attribution; high if durability/order is changed.

**Hypothesis:** the original six durable per-batch file writes (three categories ×two actions) dominate CPU work between model launches. A compatible destination/serialization change or overlapping the unchanged persistence with independent work will reduce inter-launch gaps more than norm/MLP fusion.

**Mechanism/source:** vLLM MRV2 is designed to queue GPU work without CPU synchronization, overlap next-step preparation, and keep copied buffers separate from mutable state. Its design also warns that asynchronous use can race shared buffers. This supports investigating observer work that serializes the runner, rather than blindly enabling an already-used graph. [Official MRV2 design](https://docs.vllm.ai/en/latest/design/model_runner_v2/). Durable writes must still finish before the existing external acknowledgement boundary. Linux specifies that file fsync does not by itself persist a newly created directory entry; the inherited directory/manifest durability contract needs explicit review, not a removed fsync. [Linux fsync documentation](https://man7.org/linux/man-pages/man2/fsync.2.html).

**Gain bound:** median sampled forward+gap is ~48.3196ms. If an actually exposed receipt reduction saves 10ms, 20ms or the whole ~31.13ms, the *conditional sampled-period* throughput factors are ~1.26×, ~1.71× and ~2.81×. These combine different wall/stream measurements only as sensitivity scenarios: they are not a proved critical-path partition, a prediction or end-to-end performance. A CPU replay speedup alone cannot establish any of them.

**Implementation order:** first bracket JSON, open, write, flush, fsync and close separately on one fresh bounded diagnostic; retain exact bytes and independent raw/current/worker hashes. Replay retained structured rows on an approved new NVMe output directory using the original writer; retain syscall distributions and write receipts. This is preferable to inventing a WAL or removing independent receipt classes before knowing which sub-operation costs 5ms/file. If overlap is then justified, use immutable captured row snapshots, a bounded queue, explicit failure propagation and drain/join before the original acknowledgement. Check whether the original contract requires durability before *next model execution*, not merely before external acknowledgement; if so, that boundary cannot be crossed.

**Cheapest discriminating test:** ≤30s, ≤1 CPU/256MiB, ≤1MiB new output CPU replay of a small retained receipt sample, with exact serialized-byte/hash equality and original sync operations, followed by crash/fault-injection tests around each acknowledgement. GPU test only after source and lifecycle checks pass. Reject queue overflow, missing q records, changed policy epoch, premature ACK, or unjoined writer failure. Do not retain a filesystem relocation if it merely moves latency outside the measured interval.

### 2. Qualify native local-window pruning for small SFT by locating the first full-path divergence

**Coverage:** small SFT first; compatible learner attention paths later. **Confidence:** high operation-level speed opportunity, currently low full-training qualification. **Effort:** medium. **Risk:** arithmetic/autograd high until localized.

**Hypothesis:** passing the existing 512-token local-window contract to both forward and backward avoids matrix tiles the dense mask subsequently discards. Correctly integrating this operation can remove a material fraction of small-SFT runtime without changing the model's attention neighborhood.

**Mechanism/source:** PyTorch's native efficient backward takes `window_size` and `num_splits_key`; CUTLASS backward bounds query/key iterations to the window. Current upstream also requires workspace zeroing when a window is present and handles fully masked rows. These are useful integration invariants, not evidence that the installed pinned implementation violates them. [PyTorch backward entrypoint](https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/transformers/cuda/attention_backward.cu), [PyTorch backward kernel](https://raw.githubusercontent.com/pytorch/pytorch/main/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h). Pin the installed version before applying conclusions from mutable upstream.

**Gain bound:** applying the historical 12.529× operation ratio to the 21.670/35.381s profiled local-attention share gives a conditional kernel-union factor ~2.29× (56.3% union time removed). It excludes host gaps and assumes comparable affected shapes, so it is an opportunity bound only. The actual ~15s/update pilot stays visible but remains rejected by its declared training checks. Moving 6.451% MFU to 10% needs ~1.55× throughput at the same useful FLOP accounting; the profile leaves enough conditional headroom to justify this investigation.

**Implementation/test:** reuse the paid layer33 inputs/VJPs and common checkpoint. Compare original and candidate method binding, complete call arguments, actual masks, output/gradient layouts, workspace initialization/lifetime, saved forward values and *incoming* gradients. Find the first differing layer/rank before reduction; do not infer six independent local failures from a reduced gradient. Start CPU/source analysis and sparse retained comparisons; acquire only the minimum new passive capture needed to close the gap. After qualification, one full genuine-update pilot precedes a 600s run. Do not repeat the successful layer33 split ablation without a new cause.

### 3. Overlap independent rollout/tool/reward work under a frozen policy before adding intra-layer PCIe collectives

**Coverage:** small/large GRPO collection, both independent vLLM inference recipes. **Confidence:** medium for collection scheduling, low for a numerical gain until paired. **Effort:** medium. **Risk:** policy/q/seed correctness and shared CPU/storage contention.

**Hypothesis:** a concurrency2 collector schedule preserves each original K6 attempt while overlapping GPU generation from one attempt with tool/reward CPU work from another. For standalone inference, measured same-model replicas or larger batches can exploit available cards without putting a mixed-generation all-reduce in every transformer layer.

**Mechanism/source:** vLLM data parallelism runs independent request batches on replicated weights. Its scaling guide favors pipeline placement for uneven GPU splits and PCIe-only systems when a model must be split. These are options to test with our masks, precision, model size and capacity, not guarantees about our heterogeneous GPUs. [vLLM data parallel deployment](https://docs.vllm.ai/en/stable/serving/data_parallel_deployment/), [vLLM parallelism and scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/).

**Gain bound:** if the observed ~89% collector fraction could be perfectly halved, whole-cycle Amdahl factor is 1/(0.11+0.89/2)≈1.80×. Real shared actor, storage and grading dependencies reduce this; the receipt bottleneck can also worsen with concurrency. K6 all-zero cycles have no learner time and cannot estimate training throughput. Replica scaling for standalone inference remains unquantified because no complete600s prefill+decode baseline exists.

**Implementation/test:** CPU schedule replay first with two disjoint container/task/seed/receipt namespaces, deterministic selection independent of outcomes, bounded combined CPU/RAM/storage and original grader timeouts. Preserve a frozen actor policy through all K6 attempts and reload only at the original epoch boundary. Then a short matched real collection screen, phase clocks and fresh-q checks. Before any GRPO milestone, require genuine nonzero-advantage policy updates and the complete generation/reward/update cycle. Existing balanced model placement alone proves neither concurrency nor parallel compute.

### 4. Profile and fuse only residual work outside the existing FULL graph

**Coverage:** vLLM head/sampling path; local norm/MLP kernels if a new profile identifies them. **Confidence:** low-to-medium. **Effort:** medium/high. **Risk:** arithmetic, RNG and cache mapping.

**Hypothesis:** once receipt overhead is reduced, graph-compatible native head/postprocessing or a small fused add/norm/MLP sequence can reduce the remaining launches and memory traffic. It is currently lower priority than receipt and local-attention work.

**Mechanism/source:** CUDA graphs reduce CPU dispatch by replaying kernels with fixed buffer addresses; long-lived inputs and valid graph-safe control flow are required. vLLM has backend-dependent FULL/PIECEWISE dispatch and can downgrade unsupported capture modes. The recorded actor is already FULL for its model forward. [PyTorch CUDA graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/), [vLLM CUDA graph design](https://docs.vllm.ai/en/latest/design/cuda_graphs/).

**Gain bound:** deleting the entire sampled vocabulary-head+sampler ~1.991ms from ~48.320ms gives only ~1.043× conditional period throughput. Deleting the entire existing model forward yields ~1.365× while gaps stay fixed. A faster RMSNorm microbenchmark is not evidence that actual actor Inductor failed to fuse the chain. Persistent/megakernel work needs a new measured residual bottleneck and an occupancy/register/shared-memory budget before implementation.

**Cheapest test:** inspect installed generated graph/code and a bounded actual trace to establish the native operation count and head/sampler graph boundaries. Then retained-input numerical forward checks for one proposed fusion, followed by paired graph operation timing; stop slower variants. Preserve represented inputs, selected q, raw-logit bytes, native seed/slot/RNG progression and model stop behavior. Graph staging cannot overwrite pending buffers. No sampler algorithm replacement simply to obtain capturability.

FlashAttention-4's paper reports B200 results and mechanisms including tensor memory and 2-CTA MMA. Those claims do not establish SM120 speed or availability of the same execution resources, and do not apply to SM89. [FA4 paper](https://arxiv.org/abs/2603.05451), [NVIDIA SM100 instruction documentation](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html). The retained private SM120 backward repair reduced operation errors, but original coordinate gates still fail both native and candidate. Continue accuracy localization before a performance or training integration run.

### 5. Verify actual peer paths and overlap exposed transfers; prioritize only after a phase profile

**Coverage:** sharded large SFT/GRPO and any new split inference path. **Confidence:** high that peer-capable edges exist, low that transfer time dominates the current recipe. **Effort:** low/medium for profiling, high for persistent remote scheduling. **Risk:** lifetime/order and cross-device visibility.

**Hypothesis:** replace any demonstrated host-staged GPU→GPU handoff with supported direct copies, and overlap only genuinely independent transfer/compute phases. Keep device ownership and mixed-card balance explicit.

**Mechanism/source:** CUDA requires pair-specific peer capability and peer access enablement; asynchronous peer copies can overlap work in appropriate streams. NCCL recommends verifying GPU topology/peer transport before tuning environment variables. [CUDA13 peer-memory/copy contracts](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#peer-to-peer-memory-access), [NCCL GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html). Async overlap depends on stream ordering and buffer lifetime; host transfer overlap additionally requires suitable pinned buffers. [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).

**Gain bound:** large SFT's observed ~15ms gradient synchronization is negligible against ~225s update (complete elimination ≈0.007% time gain). That does not bound packed-weight/activation handoffs, which need separate attribution. In the vLLM M2 diagnostic, whole raw D2H ~0.31ms/batch has <1% conditional period headroom. Avoid collective tuning as the first change on these measurements.

**Cheapest test:** source/call-path review and a bounded actual sharded forward/backward trace with source/destination UUID, transfer size, stream and P2P/NCCL channel joins; pair endpoint counters with the same interval. Existing peer correctness probes need not be repeated without a boot/driver/topology change. Only if a host-staged or exposed transfer is measured should a retained nonzero payload direct-copy regression precede an application pilot. Neither endpoint PCIe counters nor BAR1 size alone identifies the route or physical-cut bandwidth.

## Decision and qualification sequence

Root retains admission and GPU allocation. Continue the current native composed-loss/monitoring repair and genuine-update pilots; no GRPO optimization should bypass that baseline dependency. Prepare receipt-substage CPU replay and small-SFT divergence localization in parallel with this work. Next GPU optimization screen should target whichever of those has earned its semantic/source gate first. New complete baselines must include useful prefill+decode or the whole GRPO cycle, actual occupancy and source-pinned configurations. Qualify improvements separately for implementation repeatability, numerical accuracy and training behavior before claiming any 600s/ten-window milestone.

The ranking is for measured bottlenecks, not a permanent recipe order. Recalculate affected-time fractions after each retained change; do not multiply gains measured on different contexts, policies, phases, profiles or GPU allocations. Preserve all failed controls and keep provisional operation/pilot gains separate from numerical and sustained training-quality qualification.
