# Independent TP2 native latency closure

Actual C0 exit0 in18.427031787s. All original source/PREP/current boot/library-stat/UUID/peer/backend/changing-epoch/readiness/retirement gates passed; source and metadata only,450,245B, no DSO/tensor/model/GPU actions. Reader inherited closure time 0.05502525499468902s. The exact old process group is empty and the old job is inactive; other jobs were permitted. The mutable queue read is retained as an exact immutable owned snapshot.

Every cell is median(max(rank0 duration, rank1 duration)) from30 matching per-rank CUDA-event samples after10warmups. Rank clocks are never subtracted. Input production, peer readiness barrier and GPU reference/boolean checks are outside each event interval. Eager backend observation remains enabled.

| dtype | rows | mode | selected native | native us | PyNccl us | PyNccl/native |
|---|---:|---|---|---:|---:|---:|
| bfloat16 | 1 | eager | CUSTOM | 45.488 | 36.992 | 0.813 |
| bfloat16 | 1 | graph | CUSTOM | 12.720 | 15.888 | 1.249 |
| bfloat16 | 2 | eager | CUSTOM | 46.912 | 37.872 | 0.807 |
| bfloat16 | 2 | graph | CUSTOM | 14.416 | 15.408 | 1.069 |
| bfloat16 | 1024 | eager | PYNCCL | 544.816 | 526.976 | 0.967 |
| bfloat16 | 1024 | graph | PYNCCL | 506.528 | 502.656 | 0.992 |
| float32 | 1 | eager | CUSTOM | 44.832 | 37.408 | 0.834 |
| float32 | 1 | graph | CUSTOM | 12.720 | 15.168 | 1.192 |
| float32 | 2 | eager | CUSTOM | 46.064 | 38.032 | 0.826 |
| float32 | 2 | graph | CUSTOM | 13.856 | 16.976 | 1.225 |
| float32 | 1024 | eager | PYNCCL | 1019.648 | 1002.208 | 0.983 |
| float32 | 1024 | graph | PYNCCL | 981.120 | 977.312 | 0.996 |

Small captured native CUSTOM intervals are12.720–14.416us, compared with15.168–16.976us for PyNccl. Eager selected CUSTOM is slower than PyNccl in this diagnostic; direct CUSTOM eager controls are32.448–33.088us. Rows1024 select PyNccl in both arms; CUSTOM was not forced.

Multiplying the small graph medians by120 gives1.526–1.730ms native or1.820–2.037ms PyNccl for120 identical sequential same-shape row reductions. This hypothetical excludes other operators, collectives and overlap, and is not an actor prediction. Fixed-order primitive arms, CUDA-event/observer scope and synthetic dyadic operands do not qualify model fit, actor numerics, sampling, quality, whole-cycle speed or gain. Compiled CUSTOM equivalence to local primary source remains unknown.

Result: `latency-result-v1.json`; immutable queue: `latency-queue-snapshot-v1.json`; source reader and focused proof/cost are frozen alongside this guide. No further native experiment was launched by this reader.
