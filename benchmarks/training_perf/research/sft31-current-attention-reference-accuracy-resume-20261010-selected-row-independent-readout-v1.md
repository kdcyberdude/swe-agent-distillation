The closed two-row diagnostic passes its source, CPU command, AP/cost, receipt and retained integrity-ledger joins. It ran C0 in2.520s (worker2.440s), reading567,411,672 complete-file bytes once and selecting4,698,112 numeric bytes. This review read only small source/JSON evidence, with no payload or framework execution.

| Captured-native global row | Native vs120-digit relative L2 | Retained FP32 vs120-digit relative L2 |80 vs120 relative L2 | Max probability |
|---|---:|---:|---:|---:|
|[0,21,1298]|13.1769%|0.0692255%|1.74e-74|0.9999989301|
|[0,1,989]|3.3294%|0.3135137%|1.46e-74|0.9999837036|

Both native rows continue to fail the unchanged1% row predicate against the higher-accuracy diagnostic. Retained FP32 uncertainty is smaller on these two rows and does not explain away those failures. Agreement at80/120 digits supports consistency of this implemented mathematical reference; it is not a certified interval or a numerical qualification. The coordinate predicate remains unknown because the original whole-component RMS is absent. No threshold is waived or replaced.

The softmax probability is almost concentrated on one key and the true gQ norms are6.17e-10 and2.70e-9. That supports a hypothesis that rounding in the softmax-backward subtraction dP-u matters at this scale. The final weighted-term cancellation ratios2.49 and4.24 are moderate; they do not establish a huge final-sum condition number. Actual native score/LSE/probability/delta values were not retained, so the specific causal rounding stage remains unknown.

Pinned v8/v4 source casts the efficient SDPA Q/K/V operands toFP32. Its internal output isFP32 before the public BF16 result cast. Pinned Torch FP32 backward forms delta from the internal FP32 output and incoming gradient. Captured BF16Y therefore cannot be substituted as the actual delta operand.

The smallest proposed next correctness gate is native-only retained-input reproduction of the original four-head tiles: head20:24/query1024:1924/KVhead2/prefix1924 forrow1298, and head0:4/query0:1024/KVhead0/prefix1024 forrow989. Retain only the two internal FP32 output rows before BF16 cast, the source-matching FP32 delta scalars, selected gQ and optionally source-reviewed LSE. Use a private exact source inverse and no_grad observation; preserve original mask, layout, source, flags and cleanup. Compare delta with the existing Decimal u, then conditionally quantify the delta-only gQ perturbation. Saturation alone is insufficient to select a correction.

Proposed bounds: exclusive physicalGPU1, four native calls maximum, worker45s/queue60s, host4GiB, allocator3GiB, board-delta4GiB, fresh global-fixture integrity283,706,000 bytes and report1MiB. This is an unimplemented source proposal requiring independent review and root admission, with zero training updates and no FP64. Root keeps it subordinate to useful full-update preparation.

These are captured-native rows, not strict4/private32 IDs. The three other global nonzero failures, all zero-row failures, local rows, gK/gV, complete gradients and training quality remain outside this result. No speed, utilization, bandwidth or hardware-limit claim follows. All qualification flags remain false; neither the raw terminal pilot rejection nor the existing native scoped pilot is reversed.
