# Current small-SFT diagnostic decision

All12 selected loss/preclip-gradient rows and all6 cache/source/lease/UUID gates pass. This is one profiled update, with unchanged native math and DDP; it establishes no speed or quality best.

| GPU | Family | Fwd/back ms | Kernel union ms | No-kernel ms | Original coverage | Last local gradient ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | SM120 | 1438.23 | 1422.17 | 16.06 | 70.35% | 1132.99–1134.48 |
| 1 | SM120 | 1443.37 | 1428.34 | 15.03 | 97.64% | 1446.35–1447.85 |
| 2 | SM89 | 1451.62 | 1426.92 | 24.70 | 73.05% | 1177.93–1179.37 |
| 3 | SM89 | 1434.62 | 1415.51 | 19.10 | 69.26% | 1124.44–1125.94 |
| 4 | SM89 | 1434.43 | 1410.41 | 24.02 | 85.23% | 1307.75–1309.21 |
| 5 | SM120 | 1436.39 | 1422.12 | 14.27 | 79.43% | 1241.93–1243.35 |

GPU1 is the unique last observed local-gradient producer. Its gap over GPU4 is 137.14–140.09ms. Optimizing only GPU1 reaches another rank quickly if other arrivals remain fixed; this does not prove the complete-update critical rank.

GPU1 passes the original95% source gate at97.639%. Its attention backward/forward/replay diagnostic sums are 527.253/306.401/217.379ms. Prioritize current attention algorithms/layouts across both GPU families. Bind the actual primitive, represented inputs and incoming gradient before a component screen; reuse retained numerical references when their contract matches.

The two actual BF16 allreduces carry1,048,576 and9,666,560 logical bytes per rank. Native Seq25/26, type/dtype/nelems/ranks/external IDs and Comms IDs join CPU and kernel metadata. The installed native header defines Seq; the exact declared PyTorch commit serializes the native sequence number to that key. Runtime launch correlation and exact DDP bucket membership remain unverified in retained v1. The original all6 95% gate remains failed; no kernel was excluded to change that verdict.

NCCL durations include overlap and peer arrival. Logical bytes are not PCIe wire bytes; post-producer tails are not proved wire waits. No-kernel intervals are not proved removable launch overhead. The current1.5×/2× opportunity and time to equivalent quality remain unknown.

Primary native field semantics: [cf30153c4c13 util.cpp](https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/csrc/profiler/util.cpp).
Machine-readable evidence: `e2b_sft_current_avcache_causal_profile_resume_20261009_readout_followthrough_result_v1.json`; retained original: `e2b_sft_current_avcache_causal_profile_resume_20261009_readout_result_v1.json`.
