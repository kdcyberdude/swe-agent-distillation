# Current replica32 update6: independent measured bottleneck readout

All six actual streaming-reader receipts are C0 and their output pins join. Complete forward, backward, gradient clip, norm all-reduce, optimizer and final sync phases are present, with no out-of-window phases; all host-clock brackets pass. This is a diagnostic attribution readout with no new qualified speed gain.

| Rank | Input/target tokens | Update s | Non-NCCL compute s | NCCL s | Attention CPU region s | Direct nested GPU union s |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1614/56 | 11.495 | 5.878 | 10.058 | 4.725 | 2.132 |
| 1 | 1600/58 | 11.459 | 5.749 | 10.029 | 4.597 | 2.020 |
| 2 | 1506/62 | 11.459 | 7.147 | 9.422 | 5.250 | 1.984 |
| 3 | 1935/62 | 11.506 | 8.627 | 0.073 | 6.629 | 3.205 |
| 4 | 1253/54 | 11.459 | 6.010 | 10.017 | 3.992 | 1.534 |
| 5 | 1749/64 | 11.495 | 6.601 | 9.801 | 4.932 | 2.425 |

The original batch5 assignment joins the actual global digest3241361395b50c0e829eba1acdfb6a05491a93de27d8e7f70df59fc9b626b9e0,9,657 input tokens,356 targets, common gradient norm4.680322381729519 and Adam6. Root reports ranks3 and4 as RTX4090; model names were not newly queried here. Rank3 has the longest input sequence and rank4 the shortest.

First prepare the existing GPU-accumulator change to avoid replica CPU partial-gradient roundtrips. Pageable DtoH event sums span0.585–1.142s and HtoD0.230–0.407s, while rank3 attention includes0.870s GPU idle overlap. This supports a transfer/host-dependency hypothesis. Copy ownership and removable time are not established by these aggregate readouts. Preserve represented inputs, incoming gradients, FP32 accumulation order/precision and cast, native attention and original learner work; use targeted regressions before a matched observer-free performance screen. Absolute numerical-accuracy holds remain.

A separate CPU-only feasibility packet can examine hardware-aware permutations within each identical global batch. Preserve a bijection of exact examples and masks, global target normalization, update membership, warmup/reset and six Adam updates. A new rank assignment can change contractions and distributed reduction order, so it requires a new numerical cohort and appropriate quality evidence. This analysis implements no permutation.

Nested native attention backward and native quantized projections are the largest directly attributed compute targets after cheaper transfer and balance decisions. Their GPU unions are1.534–3.205s and1.992–2.645s respectively, but those categories and enclosing CPU regions overlap. Different asynchronous CPU/GPU durations cannot be subtracted into launch overhead.

High busy percentages include NCCL kernels and waits. Rank3 has0.073s NCCL versus9.42–10.06s on peers; this is consistent with waits beside heterogeneous computation, not proof that10s of network transfer can be removed. Non-NCCL compute is not useful MFU. No DRAM/PCIe/riser bandwidth, calibrated distributed GPU critical path or hardware limit is measured.

Roughly55% of unique runtime-correlated GPU events have direct source annotations. Another27,929–28,029 events per rank lack an enclosing annotation; this is event-count coverage, not time or FLOP coverage. Adapter and unclassified GEMM ownership remain unknown. All displayed unions, intersections and kernel/copy event sums preserve their scopes and are not additive saved time.

The profiled terminal-state finite gate remains unknown; numerical, pilot, performance, broader-quality and hardware-limit flags remain false. The existing separate unprofiled pilot does not close this profiled result. Only bounded small metadata was read on CPU46; no raw trace, tensor, framework, GPU, source or queue mutation occurred.
