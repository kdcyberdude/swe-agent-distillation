# Held graph N1 compact reader

`reader-v4.py` is default OFF. Root invokes it only after actual job completion with the exact final serialized graph V4 AP and actual six-rank receipt directory:

```
taskset -c 44 timeout 120s python3 -B reader-v4.py --run --plan /absolute/final-AP.json --active /absolute/actual-receipts
```

Run from this research directory, or use the absolute reader path. Output is JSON on stdout; root may retain it separately. The reader never admits, dispatches, changes leases, writes files, imports a framework or loads tensors/traces. Each source and metadata intake is capped at32MiB (2MiB per file), with CPU44,512MiB and120s bounds.

The reader constructs the actual V4 controller verifier and invokes its read-only `verify_combined` closure, never the dispatcher. This retains native result, packing/fill, cache, reverse-prefetch and route-finish checks, plus the V4 observer's exact six-rank ledger and finite-state checks. Device joins must equal480 (478 reverse joins plus2 graph drains), with237 raw gathers. Both graph keys,200 forward/100 VJP replays,40/20 native global fallbacks,2 barriers,8 ordered host gates, warm-only capture, graph residency/allocator peaks, all220 Adam steps and finite parameter/gradient/moment summaries remain required. The emitted SHA256 identifies the exact serialized AP inspected.

The existing source preparation already constructs the private reverse/cache route and checks `graph_factory_intercept_before_combined`; its evidence is in composition-check-v4.json. This reader reuses that frozen worker/controller route, rather than creating a new route or using a simplified count formula. Root must separately check complete source-map identity, actual runtime admission/authority, the retained whole-device memory monitor and result-directory provenance. The reader deliberately reports these separate gates as not performed. Its source proof is author-prepared, not independent review.

Missing receipts produce `incomplete_receipts`; memory, terminal-state and capture-boundary errors receive focused classes; remaining native/route/count failures retain the exact original error text. A pass covers N1 route/count/capture/allocator-fit/finite diagnostics only. Numerical, training-quality and performance promotion remain false, irrespective of observed N1 timing.
