# Current native graph-token coverage

The CPU audit exits0 after5.43seconds. Four stdlib regressions execute the exact
native graph compatibility predicate, including the512/513boundary, potential
640coverage with unchanged request/query/LoRA/microbatch guards, committed
prefill separation and uncredited scheduled slots. All original per-GPU lower/
upper useful FLOPs, step counts, sampled and uncached-prefill totals are conserved.
Original ledger/source hashes pass verification.

The actual P16384 control log records57capture sizes, maximum512. Native
compatibility requires captured `num_tokens >= input num_tokens`. The source
review preserves the conditions connecting admitted and dispatched tokens:
currentMTP/standard has adaptive verification disabled and PCP defaults to1;
subsequent padding cannot reduce the token count. This is a source-derived
coverage bound, not an observed per-call CUDA replay trace.

| GPU | No-committed-prefill steps above512 | Same category within512 | Above512 CPU interval union |
| --- | ---: | ---: | ---: |
| 0,5090 |695|12|73.70s|
| 1,5090 |717|0|77.98s|
| 2,4090 |304|0|55.40s|
| 3,4090 |328|0|58.33s|
| 4,4090 |326|0|56.65s|
| 5,5090 |736|69|77.37s|

All above-limit groups stay at or below640admitted tokens. No committed prefill
does not prove every scheduled slot was decode: uncredited slots may include
cancellation. Within-limit steps do not prove a replay. CPU interval unions
overlap with other groups and are not additive GPU phase fractions or removable
time. A640descriptor must still satisfy every other native compatibility guard.
The prospective graph screen is not admitted from these counts alone as a
speedup, quality or sustained-MFU result.

The older V149640screen was slower under GPU-ngram and earlier host supply;
its failure remains retained. CurrentMTP4/P16384 has substantially different
supply/acceptance and this measured coverage gap. The
[new candidate](../graph640_v502_cache/README.md) adds just640 while preserving
all57existing sizes, executable sources, model/precision/verifier and guards.
Native padding may select an already qualified128context q5 branch; padding
earns no useful FLOPs. No q5 count range or numerical tolerance is expanded.

See the [full CPU evidence](../../runs_graph_coverage_CPU_v502_cache/retention_manifest.json),
[native source/default review](dispatch_identity_source_review.json), and
[pinned plan](plan.json).
