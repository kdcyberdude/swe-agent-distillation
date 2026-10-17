Actual resident code generation, CPU-only preparation

prepare_graph.py uses the real stage6 extension, original retained native tensor metadata, original35-layer E2B lowerer and actual registered greedy130/131 builder. It never constructs a CUDA runtime, reads weights, allocates CUDA tensors or launches kernels. Output CUDA contains symbolic/uninitialized model buffers and MUST NEVER be executed as inference. This is graph/code evidence only.

The required --pins JSON maps absolute input paths to exact SHA256. The helper, structural auditor, raw native state, config, stage extension, persistent Python source, runtime.cc, task_register.cc and lowerer/graph must all be pinned before imports. Parent must pin the sealed stage6 manifest and remaining headers/build dependencies separately for compilation. Raw native9 metadata remains usable for CPU shapes only; its original9-case reproduction failed case79.

After primary CPU-import admission:
  original-Mirage-venv/bin/python -B prepare_graph.py --stage ART/mpk_staging_v6/source --root ROOT --state ORIGINAL_STATE --output NEW_ART_OUTPUT --target 89 --pins INPUT_PINS.json

The graph audit requires20424 tasks with exact per-type counts, single-trigger END with sole final131 producer, every model/greedy task a dependency ancestor of that final task, and separate resident_next_token output. It does not establish runtime alias/memory visibility or device progress.

compile_commands.py extracts only actual stage6 get_compile_command AST. It takes --source STAGE/python/mirage/mpk/persistent_kernel.py --settings ACTUAL_IMAGE_SETTINGS.json --output ARGV.json. Settings must supply cxx_standard from the actual serving-image compiler probe, runtime fields and exact compiler-builder keyword paths from that image. It writes commands for explicit89/120 with residentTRUE, profilingFALSE and no NVSHMEM. It never invokes a compiler/container. Stdlib tests use clearly marked path fixtures only and are not image compile evidence.

constructor_contract.json specifies a new profiler-free runtime using the actual common11 metadata ABI. Worker/scheduler geometry, backend and physical device require explicit admitted settings; no default is invented. Bind a fresh original bridge/epoch using resident_boundary_v12, which creates canonical descriptors from actual tensors and validates producer stream, pointer intervals and ownership. Do not call the older already-bound/profile factory. Native prefill plus resident B1 greedy decoding remains the intended scope; prefix reuse/resumption/cancellation/RNG/full serving are not implemented or claimed.
