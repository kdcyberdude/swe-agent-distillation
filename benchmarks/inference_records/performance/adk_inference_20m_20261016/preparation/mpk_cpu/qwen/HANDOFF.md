# Qwen hybrid-state / trained-MTP4 CPU handoff

Executable staging code is under `benchmarks/training_perf/mpk_staging/qwen/`.
Ten stdlib CPU tests pass: seven adapter/actual-checkpoint/policy tests and three
state-copy/layout tests. No Torch import, tensor loading, Docker, CUDA query,
GPU initialization, inference, reservation, profiler or compiler was used.

`adapter.py` defines an isolated target-verification transaction for one request
and version. Inputs are actual **trained** `Qwen3_5MultiTokenPredictor` proposals
and an externally supplied native rejection-sampler result, never generic
lookahead, prompt lookup, or a replacement sampling algorithm. Native MTP uses
one trained full-attention layer reused at `spec_step_idx % 1` for all four
sequential proposals. The adapter validates all 48 original GDN layers, exact
BF16 conv/FP32 recurrent state declarations, original vocabulary, seeds42/43,
accepted-prefix identity and source-hash provenance.

For accepted draft count a, the target consumes anchor plus a drafts; the final
correction/bonus is emitted but unconsumed. The retained checkpoint column is a,
and native `num_accepted_tokens` is a+1. All five rejection boundaries have tests.
Target rejected KV positions are invalidated. Cancel returns base state handles;
cross-request, stale-version, changed-plan and unresolved-draft-KV commits reject.
An executor must reconcile actual trained-MTP paged KV/slot metadata before
commit. These are opaque canonical state handles, not a claim that arbitrary
native cache pointers already satisfy this representation.

`state_copy.py` implements an exact byte-copy plan for native accepted state
selection: temporal source is `block_ids[running_column+accepted_count-1]`;
BF16 conv tail begins at accepted_count-1. Original TP1 conv dimensions are
7×10240 (kernel4-1+MTP4); FP32 temporal is48×128×128. SD is contiguous-tail;
DS requires per-channel strided row copies, matching the native fused path
instead of incorrectly calling native `get_conv_copy_spec` with DS offset>0.
Descriptors do not execute copies. A GPU implementation must handle overlapping
same-block copies with correct staging/order and real native strides.

`tasks.py` executes against the actual local checkpoint config and immutable
quality policy; `task_contract_v1.json` records its result. It rejects medium
reasoning, changed MTP/state precision, changed E4M3/dynamic/block128 semantics,
or removal of the original `mtp.fc` BF16 exemption. It declares ABI
`qwen-original-fp8-mtp4/v1` with five explicitly unimplemented task families:
original FP8 K128 projection, speculative causal conv, FP32 GDN recurrence,
trained MTP layer, and hybrid accepted-state restoration. Original MTP norms
use GemmaRMSNorm weight+1/cast staging; concat is embedding then hidden; the
fusion fc remains original BF16[5120,10240].

`inspect_sources.py` reads original safetensors JSON headers only, with zero
tensor data bytes loaded, and hashes actual native source files. Result
`native_source_headers_v1.json` records original packed projection FP8 tensors,
FP32 block scales, BF16 conv/A_log/dt_bias/b/a projections, and all MTP metadata.
Header hashes are not whole-weight hashes; reuse the existing independent
checkpoint-byte/represented-input audits. Native host source hashes require
binding to the actual serving image before any GPU admission.

Exact missing GPU operation: native
`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1775` calls
`ops.fused_gdn_decode_post_conv_mtp` with mixed_qkv,a,b,A_log,dt_bias,
state_indices,cu_seqlens,num_accepted_tokens,FP32state,output_gate,norm_weight,
out,scale,norm_eps,activation. Signature is at native `_custom_ops.py:2771`.
Native `third_party/flash_linear_attention/ops/fused_recurrent.py:103–164`
shows accepted-count-1 initial state selection, FP32 state updates and each
target-token state column. No pinned MPK task implements this complete contract;
generic BF16 linear or SM100 FP8 registration does not establish SM89/SM120
support. Hardware agent has the dedicated ABI and missing-op details.

Limitations remain explicit: this is executable CPU control-plane/state-copy
preparation, **not neural model generation, a persistent subgraph, a persistent
decoder, or vLLM integration**. Exact live stopping/EOS/cap truncation and
remaining-context draft shortening are not implemented; boundary cases that
cannot fit the full query plus correction reject for native handling. Native
sampler/RNG and trained-MTP KV reconciliation are still external requirements.
No quality, numerical, speed or persistent-model milestone is promoted.

No GPU experiment is requested yet. A complete immutable GPU task and retained
native accepted/rejected-state replay must exist first. Future admission must
retain original FP8/FP32SSM/BF16KV/xhigh/MTP4, seeds42/43, natural remaining32K
8192 caps, exact token/logprob diagnostics and original .01 relativeL2/.1
maxAbs/RMS represented-input FP64 operation gates, followed by unchanged full
corpus qualification. Passing CPU fixtures cannot substitute for those gates.
