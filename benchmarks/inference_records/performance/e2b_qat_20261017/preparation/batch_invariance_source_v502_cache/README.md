# Batch invariance as a possible quality diagnostic

The source review captures the immutable image's vLLM 0.30.0 build, commit
gced6857af, without importing Torch or executing a model. The mixed-precision
kernel chooser and Marlin class have no direct batch-invariance admission guard
in their Python bodies; the target W4 apply path calls the custom Marlin GEMM.
This observation does not establish the behavior of every compiled custom op.
The global initializer changes ATen operators, BLAS workspace, precision flags
and compile/communication settings. Enabling it is not evidence that the current
QAT/MTP4 stack is invariant or numerically unchanged.

Current [vLLM documentation](https://docs.vllm.ai/en/latest/features/batch_invariance/)
describes batch invariance as a reproducibility feature with a possible performance
cost. Its [reproducibility contract](https://docs.vllm.ai/en/latest/usage/reproducibility/)
also limits reproducibility to matching hardware and version. Neither source
certifies this pinned Gemma QAT configuration or establishes task quality.

The primary [forward-pass invariance RFC](https://github.com/vllm-project/vllm/issues/54506)
reports shape and fusion effects on another model and hardware stack. Its author
later corrects attribution based on isolated engine launches after measuring
native launch variation. This supports inspecting controlled tensors rather than
assigning a cause from token changes; it is not evidence of the cause here.

No batch-invariance GPU experiment or flag change is admitted by this review.
Any future diagnostic needs actual operator/model execution, forwarding and
observation-neutrality checks, and native controls. Original paired quality
scores, zero margin, caps and the inconclusive verdict remain unchanged.

See [hashed source review](source_readout.json), [initial source capture](source_capture.json),
and [selection/version capture](selection_source_capture.json). Captures are
read-only, GPU-free and bounded to one CPU/128 MiB; the final capture uses CPU26,
outside the measured worker's CPUs0–25. No source in a live job is edited.
