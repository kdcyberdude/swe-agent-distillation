# Closed SM89 attention policy profile

Actual V2 closed C0 in10.632s. The actual command/AP/source registry, physicalGPU3 UUID/SM89 guard, inherited lease receipts, trace pins and cleanup joined. Allfour phase summaries were independently recomputed from retainedtrace JSON. Local-default reuses the earned V1 trace after its reader-only C1; no operation repeated. Flags/classes restored and allocator ended at0 with443,351,040B peak. Host/board peaks were not saved and remain unknown.

| Shape | Policy | Backward host ms | GPU activity union ms | Uncovered ms | Backward kernel sum ms | Grid |
|---|---|---:|---:|---:|---:|---|
| local | default | 80.679 | 34.184 | 46.496 | 17.275 | [[31, 4, 1], [16, 4, 1]] |
| local | scoped_strict | 414.059 | 367.029 | 47.031 | 350.039 | [[1, 4, 1]] |
| global | default | 82.355 | 56.095 | 26.261 | 31.665 | [[31, 4, 1], [16, 4, 1]] |
| global | scoped_strict | 730.734 | 703.556 | 27.179 | 678.806 | [[1, 4, 1]] |

The same64×64 FP32 CUTLASS backward family launched16 times in eachcase. Strict split1 reduced its grid to4blocks and dominated the added GPUexecution time. Uncovered host time was nearlyflat. This diagnoses the strict kernel route; it is not a qualified training speed comparison. The currentFP32 family already uses FastF32 TensorOps by pinned source.

Prioritize a bounded strict backward width8/16/32 screen, lifting both the internalQ8 and inheritedKV4 caps in a private backward-only fork. Original forward remains unchanged. Head regrouping especially changes possible sharedGQA dK/dV accumulation and storage, so retain the same-input FP32 reference/error/zero-row/repeatability and memory gates before any pilot. Longerstrict full6 remains held.

CPU host spans, GPUactivity unions and uncovered time have separate scopes. Kernel/copy sums and individual unions can overlap and cannot be added as elapsed time. The profiler adds synchronization/observer overhead; one ordered pair and changing clocks preclude controlled performance qualification. No DRAM/PCIe bandwidth, trainingMFU, absolute accuracy, quality or hardwarelimit is inferred. Reused local-default clock/energy remains null; other NVMLenergy includes profiling/idle overhead.

Read budget was declared before actualreads: CPU43/math1/512MiB/60s,64MiB metadata/trace ceiling. Total logical reads including preliminarymetadata: 11,317,399B; no tensors/framework/GPUcalls. Fullartifact 11,106,419B fits96MiB. Allqualification flags remainfalse.
