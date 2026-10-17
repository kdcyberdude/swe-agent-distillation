# Unadmitted actual post-conv MTP5 native observer

Six stdlib schema/AST cases pass. `worker.py` is source-prepared only; it was not
imported, initialized or run. No live frozen quality worker, model policy or
source was changed. A bounded exact-image CPU import/signature check and actual
controller contract are still needed before any GPU admission.

`NativeMTPGDNObserver` delegates native load then wraps only the existing
`_forward_core_decode_spec_post_conv_fused_norm` call at original layer0 and36.
It does not replace the native operation, sampler, trained MTP predictor, KV
manager or model execution loop. When unarmed it immediately delegates. When
armed it selects one real five-token speculative request with valid native
state slots/count; shortened drafts, prefill/preconv inputs and null slots are
never relabeled MTP5.

Captures contain actual **post-convolution** mixed_qkv BF16[5,10240], a/b
BF16[5,48], output_gate/native_output BF16[5,6144], original A_logFP32,
dt_bias/native norm weights without dtype conversion, and selected original
FP32 states[slots,48,128,128] before/after. Source strides and retained strides
are recorded separately; later replay must use the actual retained layout.
Accepted-column and duplicate destination-slot remapping are explicit and
slot0 remains null. Each opaque native operation executes exactly once; its
return object is forwarded. Before-state/partial failure evidence is retained
in worker state for a CPU closure, and native-completed/metadata-validated flags
are separate.

The RPC arm guard preserves native eager32K, engine42, originalFP8/BF16,
KVauto/BF16, APCoff, TP1PP6 and trainedMTP4 on actual64layer/5120hidden/H16/HV48
architecture. Controller must independently bind complete xhigh templates,
unchanged natural seeds42/43/8192/remainingcontext policy, exact image/source,
actual hardware mapping and native-before/armed/native-after response identity.
No controller or GPU job was created. Extra diagnostic copies can perturb time
and memory; this is never a performance numerator or full quality result.

Scope excludes convolution-history before/after, full paged-KV lifetimes,
entire MTP rollback/RNG and request cancellation/resumption. These remain
requirements for complete persistent decoding. The source hook captures exactly
the operation needed to audit the prepared post-conv Task129 body, not evidence
that the full hybrid layer/model is already persistent.
