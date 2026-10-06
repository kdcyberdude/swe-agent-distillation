# Three cold connection controls

Metadata-only comparison of requested compute connections8/32/8, fixed COPY8 and unchanged cudaMallocAsync.

| GPU | case | cold32 C32 BW / mean cold8 C32 BW | C32 activity max overlap before/32/after |
|---|---|---:|---|
| 0 NVIDIA GeForce RTX 5090 | global | 1.1916 | 32/32/32 |
| 0 NVIDIA GeForce RTX 5090 | local | 1.0759 | 26/25/26 |
| 1 NVIDIA GeForce RTX 5090 | global | 1.1764 | 32/32/32 |
| 1 NVIDIA GeForce RTX 5090 | local | 1.0251 | 26/25/26 |
| 2 NVIDIA GeForce RTX 4090 | global | 0.6013 | 8/32/8 |
| 2 NVIDIA GeForce RTX 4090 | local | 0.8498 | 8/26/8 |
| 3 NVIDIA GeForce RTX 4090 | global | 0.6400 | 8/32/8 |
| 3 NVIDIA GeForce RTX 4090 | local | 0.9220 | 8/27/8 |
| 4 NVIDIA GeForce RTX 4090 | global | 0.6560 | 8/32/8 |
| 4 NVIDIA GeForce RTX 4090 | local | 0.8950 | 8/26/8 |
| 5 NVIDIA GeForce RTX 5090 | global | 1.2739 | 32/32/32 |
| 5 NVIDIA GeForce RTX 5090 | local | 1.1412 | 28/26/28 |


One cold8/cold32/cold8 sequence; separate inner8/32/8 timings retained, no repeat confidence interval.
Requested pre-Torch connection environment is attested; actual internal hardware queue mapping is unobserved.
Selected CUDA activity overlap/requested grids are not resident CTAs, SM occupancy, MFU or useful FLOPs.
Untimed profiles do not replace timed FW/BW/API intervals; initial H2D and inspection excluded.
No full-model speed, production, optimized32k capacity or whole-cycle physical-floor claim.
