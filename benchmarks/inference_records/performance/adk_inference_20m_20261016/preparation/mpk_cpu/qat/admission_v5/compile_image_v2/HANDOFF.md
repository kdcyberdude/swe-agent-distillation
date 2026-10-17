# Corrected exact QAT compiler derivation

The sealed v5 compiler draft copied MAX_WORKER_PER_SCHEDULER17 from an E2B layout. Actual QAT4workers/4local/0remote requires2; the old draft is retained and must never be compiled/admitted.

New derive.py extracts and executes only the three exact sealed-stage4 compiler AST functions: _detect_cxx_standard, _spec_decode_enabled and get_compile_command. Compiler-only torch metadata is SimpleNamespace(__file__=find_spec("torch").origin); no Torch or CUDA module is imported. Runtime metadata matches shared factory QAT4/4/0, oneGPU/B1/32768, oneKVgroup/1024pages, use_cutlass_kernel=False, no specdecode and original-QAT flagTrue. Exact source SHA is asserted before extraction. Actual staged function produces MAX_WORKER_PER_SCHEDULER2, CUTLASS0, guarded QATmacro/Torchinclude and removes fastmath.

Three stdlib tests passed: native geometry/precision flags, explicit rejection of seven runtime-configuration changes and no NVSHMEM/speculation substitution. Tests use a declared subprocess protocol fixture returning native C++20 support, so no compiler starts during checks. The primary-owned image compile will execute the unchanged native C++ standard detector against its actual image host compiler, matching runtime behavior.

compile_command_DRAFT_v2.json is the complete corrected CPU image command with readonly source/script/generated mounts and a new isolated outputdir. compile.py calls exact derive() before NVCC; additional flags only request one compiler thread, dependency/resource diagnostics and originalimage stub link path. Primary must audit full actual QAT worker resources/dependencies and compiler/native flag equality before freezing GPU admission. No Docker/compiler/GPU/reservation was started by this handoff.
