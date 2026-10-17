# E2B native-prefill / persistent-step integration, v4

This is executable development code, not a qualified inference configuration.
The 35-layer model DAG lowers through actual Mirage MPK callbacks and native
registration, including all 15 KV owners and 20 read-only shared-KV layers.
Sampling and the autoregressive token loop remain on the host. Native vLLM
performs prefill. No complete resident device token loop or full persistent
serving pipeline is claimed.

`native_export.E2BNativePrefillExport` is an original-vLLM worker extension.
Arm before a B1 request; it captures original live BF16 weights/scalars/RoPE
and copies the required native TRITON_ATTN paged-cache positions to independent
contiguous K/V tensors while original attention metadata is valid. Advanced
page/offset indexing honors actual native strides without flattening the entire
cache. These CUDA operations have not yet been exercised by this agent.

`runtime_factory.create_factory(config_path, spec_path, expected_spec_sha256,
max_tokens, caller_stream)` returns the callback consumed by `driver.run`.
The common admitted constructor is `runtime_factory_v1.factory.make_runtime`;
E2B then validates actual pointer/root-storage bindings using the separately
owned `bridge`, attaches original live tensors with real MPK `attach_input`,
lowers the model, compiles, and returns `OnePassStep`. Source imports also require
sealed `device_v3/{decode_graph_v3,lowerer}.py` and the original native identity
module. The outer admission controller owns PYTHONPATH/source pinning.

`driver.run(llm, public_request, state_path, generation_config_path, max_tokens,
runtime_factory, output)` uses actual `LLM.collective_rpc` and native generate
APIs. Native prefill generates exactly one token; the host loop consumes it at
absolute position P then increments positions. Effective native generation
configuration must retain EOS 1/106/50, including primary-EOS stop_reason=None
and additional-EOS stop_reason=token. No verifier/reference input is passed to
this path. Comparing against retained outputs belongs to the external controller.

Only the first actual model-step trace is exported; the compiled profiler buffer
is reset before every step. Subsequent exports are suppressed without changing
the compiled profiler pointer. This remains a profiled development candidate;
no production timing claim follows from it.

CPU evidence is retained under preparation/mpk_cpu/e2b/integration_v4:
- Actual raw-state binding checks; native raw state is NOT qualification: an
  independent native reproduction failed case79 (217 vs218 tokens).
- Real Graph::view regressions (6 cases), then full 909-node graph codegen
  (20,167 expanded tasks /845 events) without workaround on repaired stagev3.
- Actual CPU Torch attachment/codegen (3 cases) for canonical external names.
- Actual-source native stop-policy regression for all EOS and length stopping.
- Original failed import/stride attempts and diagnostic workaround retained.

The symbolic full-graph CUDA artifact allocates uninitialized model inputs.
NEVER execute it as model inference. A GPU candidate must instead bind original
native tensors via this factory and generate its own initialized runtime code.

Outstanding gates: actual native export/import, cache values, first/full-step
BF16 numerical comparisons, natural token equality, scheduler forward progress,
full-model execution trace, GPU resource/static-shared-memory launch budget,
unchanged full quality corpus, realistic dynamic 20K–26K 32K tool histories,
prefix reuse/cancellation/resumption/concurrency, and exactly600s matched final
performance/power/bandwidth. The current factory compiles one request/process;
repeated-request scratch lifetime/reuse must be audited before serving claims.
