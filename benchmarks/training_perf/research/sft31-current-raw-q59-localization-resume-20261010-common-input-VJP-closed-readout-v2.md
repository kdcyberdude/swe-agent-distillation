The common-input VJP diagnostic closed C0 in4.850882s at2026-10-09 19:52:19.703081UTC. Both complete q59/q58 raw-decoded BF16 weights exactly match the actual native fixtures. For both1024/201 chunks, native repeats, raw repeats, common-input pairs and captured-native gI replay are exact, finite and have zero recorded coordinate/row failures:16 original BF16 matmuls total.

This supplies no evidence of a local raw-decoder/original-GEMM difference for these actual two projections and native incoming gradients. It does not establish independent absolute accuracy or explain the rejected raw route's broader quality regression. q59full1024 relativeL2 is undefined because its FP32 metric reference norm measured zero; the other chunks report zero relativeL2. Native q59's own frozen VJP cannot directly cause its already-present LoRA-B gradient difference.

Source-contract operation flags were allFalse and restored. Actual inherited lease checks passed. Allocator returned0→0 with661,796,352-byte peak and no cleanup errors. Worker elapsed3.707096s is diagnostic; no performance or hardware-limit claim follows.

Capture CUBLAS configuration and original second-chunk W layout remain unknown. Replay required CUBLASNone without mutation and reused first W layout; captured-native replay stays contextual even though it was exact. No new FP64/reference contraction occurred. Numerical, pilot, broader quality and performance promotion remain held.

The next root decision is a separately prepared raw-only original update1 counterpart capture, comparing upstream h/gO against the earned native fixture. This metadata-only readout read no frameworks, GPU, arrays, weights or payload/reference bytes.
