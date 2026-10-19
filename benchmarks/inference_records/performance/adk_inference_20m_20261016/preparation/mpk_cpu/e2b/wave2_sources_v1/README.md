# Wave2: candidate persistent worker primitives

These are actual `__device__` callbacks accepting original MPK TaskDesc pointers,
not host fallbacks or independently launched production kernels. The compile-only
translation unit instantiates callbacks behind `__global__` test entries but
contains no host entry, allocation, launch or CUDA device query. Production use
requires applying the patch to an isolated versioned runtime and compiling its
actual generated scheduler dispatch.

Implemented bounded subset:

- Ordinary weighted/unweighted RMSNorm for width256/512/1536, one row per
  128-thread task. FP32 reduction, represented BF16 normalization result before
  original learned BF16 multiplication, epsilon1e-6, no weight+1. Shared memory
  requirement16bytes. The reduction ordering differs from some native kernels;
  native represented-BF16 and FP64 numerical gates remain mandatory.
- Original-cache NeoX RoPE for head256/512 using the original BF16 combined
  cosine/sine cache and device int64 position. Full proportional512 cache must
  contain64 active frequency pairs followed by192 identity pairs; no frequency
  regeneration or contiguous128 substitution. Q8 instantiated in CPU compile;
  K1 uses the same generic callback but was not separately instantiated yet.
  Input/output storage must be disjoint. No shared memory required.

`gemma4_primitives.patch` adds callback inclusion, task IDs122/123, task registrar,
Graph.register_task mapping, and guarded public builder methods. It applies cleanly
against the actual retained Mirage checkout without modifying it. Header contents
are also embedded in that patch; integrate exactly one copy. Registrar C++ has
not been compiled as part of the Mirage extension, and generated persistent
scheduler dispatch has not been compiled or executed yet.

Six CPU AST/API guard/source tests pass. CPU nvcc compiles actual TaskDesc callback
instantiations for SM89 and SM120, with original flags including fast-math but
explicit rn arithmetic intrinsics in the callbacks. Both compiled without warnings.
The exact source/compiler/command/object hashes are retained in
`preparation/mpk_cpu/e2b/device_compile_v1.json`. Outputs stay under
`/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_cpu_e2b_primitives_v1/`.
No GPU, numerical, generation, persistent-subgraph or full-model result is claimed.

Remaining before GPU admission: compile actual modified C++ registrar and generated
scheduler in a sealed stage; validate builders with real symbolic input/config;
instantiate K1RoPE; bind original retained model input snapshots and original native
RoPE/weights; preserve frozen BF16/F64 thresholds, nondefault stream, trace and
positive/negative selector checks. Then coordinator may admit a bounded operation
screen on physicalGPU2 SM89 and physicalGPU0 SM120. This is still an operation
screen, not the requested model-decoding milestone. Failed numerical gates reject
this candidate and retain inputs/outputs; slower code cannot promote. No automatic
full quality job follows. GPU handoff exact command/immutable stage is not ready.

GELU(tanh)-multiply is deliberately not implemented in this subset: installed
Python forward_native's separate GELU BF16 rounding is not proof of its custom
CUDA kernel's fused intermediate ordering. Obtain/pin the exact custom CUDA
implementation or bind a native represented-input observation before writing and
qualifying that task. No SiLU or alternate GELU substitution is allowed.
