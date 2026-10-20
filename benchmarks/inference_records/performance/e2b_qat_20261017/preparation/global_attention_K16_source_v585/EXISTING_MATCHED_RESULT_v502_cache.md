# Existing matched full-value M64/K16 result

The [source comparison](../global_attention_full_value_v502_cache/cross_session_K16_equivalence.json) restores the entire queued module AST to the already closed full-value candidate by removing only three initial host assertions and three initial kernel static assertions. All four original operation geometries satisfy those guard requirements symbolically.

The [independently closed operation](../global_attention_full_value_v502_cache/RESULTS.md) already passes all original FP64 cases, but qualifiedM32/candidate graph ratios are 0.5380–0.5480 on5090 and0.6447–0.6467 on4090: both performance gates fail. All original outputs, source pins and failed host readback/correction are retained.

The pending compiler may still establish exact emitted-code identity. Guard additions alone do not establish a new performance mechanism; the negative matched evidence is available before considering another unchanged GPU operation. No queued source, pinned README, manifest, job order or live worker is changed by this sidecar.
