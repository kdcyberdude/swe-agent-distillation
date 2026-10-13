# Gemma 4 E2B: isolated Mirage inference candidate

Status: **implemented in an isolated Mirage worktree; native and CUDA builds
pass; numerical/performance GPU screen queued; not installed in training**.
This is a local response to the 13 October 2026 request to optimize E2B GRPO
inference with Mirage while the baseline work continues. No existing training
source, runtime environment, lease, or baseline receipt was modified.

## Sources and implementation

Mirage was downloaded before implementing the candidate:

- Repository: <https://github.com/mirage-project/mirage>
- Branch: `mpk`
- Commit: `f9eb70c254acefc9f3667b2a973d0dcf25471fce`
- Local checkout: `/alex/gemma-swe-training-perf/e2b-mirage-20261013/upstream`
- Source license: Apache 2.0, retained in the checkout.
- Implementation worktree:
  `/alex/gemma-swe-training-perf/e2b-mirage-20261013/implementation`
- Implementation branch: `codex/e2b-lora-decode`.
- CUTLASS submodule: `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`.
- JSON submodule: `8c391e04fe4195d8be862c97f38cfe10e2a3472e`.
- The native extension is built only in that worktree, using an isolated uv
  dependency cache. The original checkout and baseline environment are intact.

The implemented MPK operator is `PersistentKernel.lora_linear_layer`. Its CUDA
implementation is `include/mirage/persistent_kernel/tasks/ampere/lora_gemv.cuh`.
It has coherent Python, task-graph, C++ code-generation, task-ID, and runtime
registration. It partitions base weights, LoRA B, and outputs consistently while
reading current X/A/B/scale tensors; it does not merge adapter weights.

Six standalone launch variants compare a two-stage implementation with a fused
implementation at different warp/tile sizes. The fused version recomputes the
32-element down projection per block to save a launch; whether that tradeoff
helps depends on the shape and GPU. Both versions round the base projection
and LoRA down projection to BF16 before the FP32 update accumulation, matching
the native intermediate stores. Reduction order still changes and needs GPU
numerical qualification. The MPK task uses the fused variant with a configurable
output partition. Neither route implements backward.

The new operator is explicitly restricted to the 128-thread worker architecture
path, BF16, batch one, single-token decode, and rank 32. It rejects incompatible
strides and partial output partitions. The standalone dispatcher currently
supports K=1536/2048/4096/6144/12288; it is not complete coverage of every E2B
projection or a Gemma model builder.

The following graph helper was the initial preparation candidate and remains
separate from the implemented MPK operator:

`mirage_e2b.py` adapts the algebra demonstrated by upstream `demo/demo_lora.py`
into a BF16, rank-32, single-token projection candidate. The graph computes
`X W.T + scale * ((X A.T) B.T)` and uses the real transpose strides of PyTorch
linear weights. The runner takes current represented tensors on every call;
it never merges or caches adapter weights. It rejects training/autograd,
prefill, other ranks, mismatched shapes, implicit dtype conversions, and CPU
execution. Native LoRA scaling is supplied explicitly as a tensor.

The graph is a proposed arithmetic change: its intermediate BF16 rounding can
differ from Unsloth's `addmv_` epilogue. CPU algebra tests do **not** establish
compiled numerical correctness, a speedup, or preservation of training quality.
There is no runtime monkey patch or trainer integration at this stage.

## Compatibility findings

The audit verifies copied source bytes against the pinned Git commit, then
executes only upstream's shared-memory-capacity function without importing
Mirage or initializing CUDA. The SM89 branch accepts 101,376 bytes; the SM120
branch raises `Unsupported compute capacity: 120`.

Two additional constraints in the clean pinned source matter for a full
persistent-kernel port (line numbers refer to that source):

- `python/mirage/mpk/persistent_kernel.py:2436` dispatches dense linear tasks to
  SM80/SM90/SM100 families and rejects SM120 at line 2447.
- The same file at line 1424 permits nonzero attention windows only on SM100.
  E2B uses a 512-token window in its sliding layers.

No Gemma builder exists among the seven copied model builders. E2B needs mixed
256/512-dimensional attention, 20 shared-KV layers, per-layer embeddings,
Gemma normalization/RoPE, final logit softcapping and fresh rank-32 adapters.
Substituting a Qwen/Llama demo would change the model.

These are blockers for the **stock full-model CUDA/MPK integration**. The new
LoRA task has a dedicated SM120-compatible implementation without loosening
unrelated attention or linear dispatch guards. These stock constraints do not establish
that Mirage's separate Triton superoptimizer backend cannot handle the isolated
LoRA graph. That backend remains an untested route for the RTX 5090. SM89 source
acceptance alone does not establish that the RTX 4090 path works either.

## Existing performance bound

The retained E2B baseline used 31,488-token real prompts, eight retained responses
per GRPO group, native B1 generation, and rank 32. Across its six training cycles,
generation took 663.462 seconds out of 2,160.897 seconds (30.703%). With all other
work unchanged, doubling **all generation** gives a 1.181x whole-cycle bound;
free generation gives a 1.443x bound. A LoRA-only optimization affects a smaller,
currently unmeasured fraction. These are derived bounds, not Mirage results, and
cover all retained cycles rather than only the requested 900-second window.

The audit and source hashes are retained in
`/alex/gemma-swe-training-perf/e2b-mirage-20261013/preparation.json`.

## Verification and retained receipts

The initial graph/audit CPU checks passed (10 tests):

```sh
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python benchmarks/.venv/bin/python --with pytest python -B -m pytest -q -p no:cacheprovider benchmarks/training_perf/test_mirage_e2b.py
```

Additional completed checks:

- Five CPU frontend regressions, including a padded-weight stride regression
  that failed before the guard was added.
- Real compiled Cython/C++ task generation for three projection shapes, checking
  every input/output byte offset and task binding. Receipt: `real_codegen_cpu_v2/`.
- Standalone CUDA library compiled for SM89 and SM120. Receipt: `build_v1/`.
- Full Mirage native extension built and imported. Receipt: `native_build_v1/`.
- Generated MPK scheduler and LoRA task compiled for both SM89 and SM120 using
  the production compiler-command builder with explicit architecture targets
  instead of GPU probing. Receipt: `task_compile_v1/`.

These receipt paths are under
`/alex/gemma-swe-training-perf/e2b-mirage-20261013/`. Builds were CPU-only and
bounded to two cores; CUDA compilation does not establish CUDA execution.
The complete source patch and hashes are retained in `implementation_v1/`.

## Pending GPU qualification

Queue label: `mirage-e2b-lora-operation-v1`. The immutable worker, source copies,
specification, and manifest are in `research/mirage_e2b_20261013/`.
The job reserves all six benchmark GPUs for an isolated comparison, computes
sequentially on physical GPU0 (5090) and GPU2 (4090), and has a 180-second,
6-GiB host-RAM limit. Physical GPU6 is excluded. It waits for existing owners;
low utilization does not permit overlapping their measurements.

The screen compares ten E2B projection shapes and six launch variants against
native BF16 `mv/mv/addmv`, using identical represented inputs, an FP64 reference,
and a staged-rounding reference. Tolerances are frozen before execution:
relative L2 error at most 0.01 and max absolute error/reference RMS at most 0.1.
These are conservative operation-screen thresholds, not model-quality gates.
It retains error distributions/outliers, native controls, first-case inputs,
eager wall times, and CUDA-graph replay elapsed times. Failing candidates are not
timed. This screen uses synthetic inputs at real shapes, not retained model
activations or near-32k rollouts.

The MPK scheduler execution test is prepared at
`tests/runtime_python/test_lora_gemv/test_lora_linear_testmode.py` in the worktree.
It requires `--output`, retains generated code and inputs/results, and changes
both A and B between calls to test fresh adapter use. It has not run on a GPU.

No speedup is measured or claimed yet. Successful operation screens must be
followed by real activation/logit and behavior-logprob checks, post-update adapter
synchronization, and matched near-32k rollouts preserving all G8 responses.
Finally measure useful tokens/s, board energy, and the full GRPO cycle against a
matched control. Learner gradients remain native. Operation timing alone cannot
establish a GRPO speedup or equivalent training quality.
