# Pinned W4A16 adapter source check

All eight copied adapter/selector files exactly match the original V18
source bytes. The container was never started and had no model/data mounts,
GPU access or network. [The reuse audit](historical_reuse.json) verifies both
the prior source text and current copied-file hashes.

Reuse the original group32/BF16 eligibility and V39 GPU operation evidence.
Machete requires Hopper, Conch rejects group32, and Exllama requires FP16
activations. The Triton adapter accepts the schema but was slower in the
retained V39 screen. The BF16 represented-weight cache had shape-dependent
regressions and an additional3.75GB/card capacity cost. No repeat or serving
switch follows from this source inspection.

Humming remains eligible in V18's mocked-capability CPU checks and has no
corresponding GPU operation result in that comparison. A new screen needs a
projection bottleneck in the V261 profile, the unchanged represented-input
FP64/numerical contract, real execution on both architectures and timings
including the relevant dispatch path. Eligibility does not establish any
of those properties. The later audited V261 trace now supports the separately
completed [V273 operation comparison](../humming_projection_v273/README.md).
This source check itself executes no Humming kernels or serving change.
V273's initial GPU results fail the unchanged FP64 outlier gate on both
architectures; its independent CPU closure is queued. No serving switch follows.

The separately copied [V270 helper receipt](humming_helper_receipt_v270.json)
identifies additional preflight requirements. Its conversion path reads
`input_size_per_partition` or `input_size`, `output_partition_sizes`,
`params_dtype` and `has_bias`; V39's minimal generic module does not supply
those attributes. Preserve the real fused partition order and BF16 dtype.
The compute config reads `VLLM_HUMMING_USE_F16_ACCUM` independently of Torch's
matmul flags. Any candidate must explicitly require this setting off and
verify the resulting compute config before the original FP64 comparison.
These are inspected source requirements, not an executed conversion or
proof of numerical equivalence. The original eight-file receipt is preserved.

The separately copied V277 kernel-config source and
[native selector CPU check](native_selector_CPU_v277.json) confirm that
`linear_backend_per_quant={"mixed_precision":"humming"}` is accepted by the
actual native config/filter path. Other layer types retain automatic selection.
No engine or CUDA initializes in that check; it does not qualify eligibility,
weight conversion, model execution, numerics or speed. The failed operation
gate remains binding despite this available configuration path.

The upstream [selector](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/__init__.py),
[Machete](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mixed_precision/machete.py),
[Conch](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mixed_precision/conch.py),
[Triton](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mixed_precision/triton_w4a16.py)
and [Humming](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/kernels/linear/mixed_precision/humming.py)
sources were reviewed for context. Current upstream files are not substituted
for the pinned image; its copied sources and existing results govern this
decision. No install, JIT, CUDA import or backend change was performed.
