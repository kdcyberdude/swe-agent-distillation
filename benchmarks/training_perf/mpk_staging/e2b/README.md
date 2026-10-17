# E2B decode staging

`decode_graph.py` constructs and emits a complete 35-layer single-token task DAG
from the original local E2B configuration without importing Torch/vLLM, reading
weights, probing CUDA, or allocating KV. The emitter checks the entire required
operation set before emitting anything. `--root ROOT --output JSON` writes the
source-bound executable graph specification. This is **an unlowered graph**, not
working persistent decoding, generation or vLLM integration.

Tasks preserve the original 15 KV-writing layers and 20 shared readers, including
shared sliding owner13/full owner14. Original BF16 projection boundaries, ordinary
RMSNorm's BF16 cast before learned-weight multiply, full512 proportional RoPE
with64 active half-pairs, PLE, double-width shared-layer MLP and layer scalars are
explicit. Supplied scalar tensors must be original model buffers, not re-created
host float constants. Softcap remains three represented BF16 operations.

`semantic_fixtures.py` is a CPU oracle only. Four deterministic tests compare the
norm directly against an AST-extracted actual pinned vLLM IR function, check the
noncontiguous proportional-RoPE identity lanes, sliding-window endpoints, and a
fixture that distinguishes fused FP32 from the required BF16 softcap boundaries.
Seven stdlib graph/config/source tests also pass. These fixtures establish no
real-model numerical, functional or GPU execution result.

Native prefill is an acceptable next stage but must export/cache-map all15 owners
and original RoPE/scale tensors. The graph currently assumes an externally
validated contiguous cache adapter; there is no paged-vLLM adapter. `DecodeProgress`
is only a host contract fixture, not a device token loop. `next_position` denotes
the last consumed token before the next acceptance; prefill logits generate the
first accepted token. Cancellation/resumption and stochastic sampling remain
unimplemented and must not be inferred from this greedy contract.

Missing exact lowerings are `lookup`, `mul`, `bf16_linear`,
`rmsnorm_cast_weight`, `add`, `slice`, `gemma_rope`, `kv_store`,
`gemma_attention`, `gelu_tanh_mul`, `gelu_tanh`, `div_scalar`, `tanh`,
`mul_scalar`. Existing MPK methods cannot be substituted without semantic checks:
SM120 linear dispatch rejects; sliding paged attention rejects both89/120;
ordinary RMSNorm dispatch on120 selects the Hopper task; elementwise add selects
SM100 unconditionally. The independently owned hardware reproduction is
`../hardware/reproduce_api.py`; its graph must be discarded after rejection
because upstream mutates before asserting. No GPU experiment is requested yet.

Next admission requires implementing these device tasks, linking them into the
MPK scheduler, and CPU compiling a representative real-layer chain on both89/120.
Then request one GPU of each type through the primary coordinator, compare the
original represented tensors/native BF16 and independent FP64 gates using the
existing unchanged tolerances, and retain an execution trace. A complete decode
milestone also requires imported native cache state, working natural generation,
retained offline-native token/functional comparison and a trace demonstrating the
persistent launch spans all35 layers and the stated token progression. Until then
this stage is CPU-ready graph preparation only.
