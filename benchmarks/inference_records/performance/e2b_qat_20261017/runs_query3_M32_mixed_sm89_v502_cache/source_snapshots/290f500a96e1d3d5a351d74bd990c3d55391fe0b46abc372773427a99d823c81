# Three-query M32 operation for native MTP2

The completed native MTP2 screen reports48.66–48.95% useful MFU, pending its
original independent closure. The current five-query guard does not select
three-query verification groups. With8query heads and1KVhead, nativeM16covers
two query positions per block; M32covers four. For three-query groups, M32may
reuse each loaded KVtile across more queries. Fewer blocks, larger resource
reservations and extra padding may outweigh that reuse. No gain is assumed.

Test only max_query3/global512 with M32/four warps. Keep the entire original
native kernel, FP32 reductions, masks, causal/page handling and normalization.
Other query counts, local attention and prefills retain native operation
dispatch in this diagnostic. No current serving helper or running job changes.

Use the retained original31,485-token controlled-retrieval representedBF16Q/K/V,
not verifier data or an ADK actor capture. Cases are nativeq1/2/4/5 guards,
64/80/128physically disjoint near32Kq3contexts, ragged causal/page boundaries
and finite negative scores. All valid KVpositions and full output coordinates
use fresh CPUFP64 references under the unchanged0.0078125normalizedRMS,
0.0625max-excess and0.015625candidate/nativeRMS limits. Whole outputs must be
finite and each backend's eager/graph output words must agree. Numerical
qualification precedes ten alternating warm/256MiB-evicted eager/graph timings.

Only a tested architecture/context count with all numerical cases passing and
native/candidate graph ratio at least1.10in BOTH cache states may enter a later
candidate shortlist. IndependentCPUrecomputation and an actual combined-model
branch/committed-position witness remain required before any serving trial.
There is no automatic range sweep, model integration or quality promotion.

Two bounded operation jobs, physicalGPU0/SM120andGPU2/SM89only; each4CPU,
24GiBqueue/22GiBDocker,12GiBtorch-reserved/16GiBaddedGPUmemory,
380schild+20sownedcleanup/420swhole. Existing FIFO, leases and live owners take
precedence; GPU6excluded. Generated tensors/caches stay onAlex. These operations
measure neither usefulMFU, whole-serving power/bandwidth, sustained600s nor
task accuracy. Preserve all partial and failed outcomes.
