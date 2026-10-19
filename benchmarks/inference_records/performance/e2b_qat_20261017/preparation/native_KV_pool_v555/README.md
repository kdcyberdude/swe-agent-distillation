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

The [memory97 extension](memory97_capacity_v567.json) uses four original CPU560-audited usage points per rank and its native aggregate745,829. Exhausting the bounded integer-multiple possibilities gives exactly one solution:165,929blocks on5090ranks0/1,165,718on5090rank5and82,751on each4090. This reproduces all24audited scalar points with the exact installed method; the earlier native count-path and rational-separation proof remains unchanged. It reads one existing config-label sample and reuses CPU560's original full-source verification without rescanning telemetry or launching a GPU probe.

The4090pools are6.34%smaller than the valid P16384/memory95control, despite being6.59–6.64%larger than the rejected P32768/memory95pools. The5090pools remain2.50–2.62%smaller than the control. These are observed allocations, not causal speed comparisons or future headroom guarantees.

All original performance and quality gates remain. Both P32768runs are rejected:149invalid observations at memory95and383at memory97. The latter's original positive audit fails and its independent forensic audit passes, preserving completed and partial attempts. The valid short-screen best remains45.18–45.64% useful MFU. No additional GPU probe was launched for this reconstruction.
