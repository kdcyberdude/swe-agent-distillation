# Wave3 CPU candidate

Adds actual persistent task callbacks for add/multiply, original scalar multiply
with BF16 **or FP32** buffer dtype preserved, BF16 GELU(tanh) and GELU(tanh)*up,
embedding lookup, slice, and separately represented divide/tanh/multiply30.
The new task ID is125. `python_linear.inc` routes B1 original BF16 matrices to
existing Ampere task `linear` for SM89/120 with exact N64/K128 restrictions,
reusing hardware agent's compile evidence rather than changing its generic API.

`gemma4_decode_tasks_v3.patch` **supersedes** the wave2 primitive patch, and includes
its122/123 RMSNorm/RoPE callbacks. Apply once against the original pinned bytes;
then integrate the separately owned attention124/owner127 patch in a versioned
stage. It does not contain QAT126. No original or live files were modified.

Seven additional API/source tests pass. All new callbacks compile CPU-only into
SM89 and SM120 objects, at actual E2B sizes. Receipt
`preparation/mpk_cpu/e2b/elementwise_compile_v3.json` captures the directly compiled
header/TU and intermediate registration patch hashes. Additional always-on C++
registration shape guards were added afterward; the final patch SHA is in the
handoff manifest. Directly compiled CUDA bytes are unchanged, so no duplicate
callback compilation was needed. Whole C++ registration/graph linkage remains a
coordinator staging check.

`lowerer.py` connects every operation of the real35-layer DAG to actual patched
MPK APIs and dedicated owner-store/attention callables. It uses no fake task
registrar or fallback native operations. `build(graph)` requires all actual model,
original-buffer/RoPE and native-prefilled contiguous-KV symbols before emitting.
It has not yet run against a rebuilt Mirage extension, so complete graph lowering
and generated scheduler compilation are **not established**. Original scalar
dtype metadata remains pending the real native9 state observer; caller must
provide actual loaded tensors rather than infer default dtype.

`decode_graph_v3.py` preserves wave1 graph source with one descriptive correction:
GELU's node metadata states `bf16_gate_before_mul`, replacing the ambiguous earlier
`fused_float_intermediate` flag. The v1 graph was never lowered or executed; its
bytes remain preserved. The new callback materializes BF16 activation before
multiplying original up input. Installed native Python and current official vLLM
CUDA source describe that boundary; exact installed CUDA commit gced6857af source
was not retrievable from its official hash/tag. A native represented-input GPU
comparison is mandatory before asserting compatibility, without relaxing gates.

`prepare_chain_cpu.py` is the next genuine code-generation reproduction: it uses
real CyKNGraph/DTensors and the actual generate_task_graph API after rebuilding
registration into an isolated stage, with CUDA access blocked. No code-generation
execution is claimed yet. See BUILD.md. Full generation, persistent model token
progression, native-prefill cache import, trace and vLLM integration remain open.
