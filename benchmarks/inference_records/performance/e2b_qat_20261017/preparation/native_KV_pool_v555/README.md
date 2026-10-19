# Native per-engine KV pool reconstruction

The installed frontend sums `num_gpu_blocks` from engine ready responses. Thus the identical cache-config count under six engine labels is a DP aggregate, not six equal pool capacities. The other cached token-capacity/concurrency fields keep their first populated ready-response values. These labels cannot directly establish each rank's headroom.

The installed `BlockPool.get_usage()` returns `1 - free/(num_gpu_blocks - 1)`, excluding one null block. One streaming pass over each closed metrics file verifies its original SHA256 and reproduces every interior usage sample exactly with the minimum feasible rational denominator. The [initial readout](pool_readout.json) conservatively leaves integer-multiple ambiguity unresolved.

The [separate aggregation proof](capacity_proof_v557.json) resolves it: adding one null block per engine, the six minimum counts already sum to the native aggregate. Any larger integer multiple would exceed that total. Aggregate counts below1e6 bound every denominator; rational separation exceeds the native FP64 division/subtraction rounding bound. Exact captured ready-response, scheduler, manager, coordinator and pool source closes the count path; the native summation statements also execute on scalar fixtures without Torch or a model.

| Physical ranks | P16384 pool blocks | Rejected P32768 pool blocks | Observed change |
| --- | ---: | ---: | ---: |
| 5090:0/1 | 170,176 | 159,059 | −6.53% |
| 5090:5 | 170,183 | 158,832 | −6.67% |
| 4090:2/4 | 88,350 | 77,596 | −12.17% |
| 4090:3 | 88,350 | 77,638 | −12.12% |

The sums are775,585 and709,780, matching the respective shared labels. These are actual scheduler pool block IDs across hybrid groups, including each pool's null block. They are not homogeneous logical tokens or bytes. Different startup profiling/allocation conditions can contribute; this is not a single-cause attribution, future memory-safety prediction or measured gain from raising the memory fraction.

All original performance and quality gates remain. P32768's149invalid observations are still rejected; the valid short-screen best remains45.18–45.64% useful MFU. The separately queued memory97trial keeps its native startup/graph-memory guards and needs original positive closure before any performance claim. No additional GPU probe was launched for this reconstruction.
