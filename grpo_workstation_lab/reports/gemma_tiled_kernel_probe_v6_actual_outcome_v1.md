# Kernel6 actual CUDA outcome

One controlled attempt passed all four original numerical gates: full and sliding attention on RTX5090 and RTX4090. BF16 input/output tensors use the separately versioned FP32 efficient-attention work implementation. Every case records efficient forward and recompute/backward dispatch without a math/flash fallback.

[Raw result](../experiments/GEMMATILEDKERNEL6/result.json), [original-run cleanup audit](../experiments/GEMMATILEDKERNEL6/parent_terminal_summary_v1.json) and [independent terminal review](gemma_tiled_kernel_probe_v6_independent_terminal_review_v1.md) bind actual tensors, source bytes and invocation. Earlier failed or rejected packages remain preserved.

This qualifies the short primitive only. A matching BF16 policy factory and learner/replay still need independent review and actual full-model parity, memory and training qualification.
