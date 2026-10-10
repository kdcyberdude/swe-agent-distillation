# R32 GPU accumulator: independent source review

PASS for source readiness; no blockers. Root actual admission and GPU runtime remain held. All52 source pins match (4,466,261B). The focused existing proof passed in0.0127s onCPU46 under256MiB AS, with no framework import or retained tensor/GPU access. Its frozen JSON write was captured in memory and its own AS setting tightened to the assigned bound; checks were unchanged.

The whole candidate has exactly three inverse seams: allocate Q/K/V accumulators on their input GPUs; remove per-chunk explicit K/V CPU staging; stage the three complete accumulators to CPU once before the identical original CPU BF16 casts and returned-gradient transfers. Q remainsBF16, K/V remainFP32. Reverse query-chunk/head/replica loop order, partial slices and addition expressions match the previous R32 body. Real local2/global8 symbolic backward execution confirms contribution order and final CPU staging. This is not actual CPU/CUDA floating equivalence.

Both arms use earned privateR32 grouping, unchanged native forward and the same strict nested-gradient helper. Local/global each run CPU twice and GPU twice, one unprofiled and one profiled:8operations total. Y/gQ/gK/gV retain existing paired/reference error metrics and add repeat/CPU-pair hash diagnostics. Old absolute/reference/zero-row failures stay held.

The actual helper signatures, private scaffold inverse, strict receipt key mapping and backend namespaces fit. Prepared and runtime queue paths are distinct: the former checks the future exact manifest without claiming live argv; the latter verifies real job.json/output/sys.argv and physicalGPU3 lease/UUID/SM89 before framework work. MF registry is preparation.sources plus PREP and AP hashes only; independent review is bound through AP.

Inherited watchdog/alarm,3GiB allocator/4GiB host and board bounds,90s worker/120s queue,64MiB artifacts/16MiB perfile/1MiB report, strict cleanup, flag restoration, allocator cleanup and primary-error preservation remain present. A hard resource exit remains a queue failure. Actual root source/reference cost admission is still necessary.

Root may admit the boundedGPU3 probe. Actual repeat/CPU-pair floating gates, cleanup and measured operation cost determine whether aSM120 follow-up is useful. No numerical, pilot, performance, broader-quality or hardware-limit qualification is granted by this review.
