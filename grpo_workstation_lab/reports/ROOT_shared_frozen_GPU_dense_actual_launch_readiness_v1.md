# GPU-dense standalone launch handoff

CPU packet e354cc56…87767 (77 pins) and independent review9762f0a2…15248 are sealed. Six parent and four worker checks passed. Current ID2 update/fresh qualification remains pending; substitute its actual closed SHA below. This projection does not authorize execution.

```text
env PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/launch_ROOT_shared_frozen_assigned_six_GPU_dense_v1.py --execute --preparation-sha e354cc5649fd4afcd48b8931f881475ce94201699126552adbe6513bfd487767 --review /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/shared_frozen_assigned_six_GPU_dense_v1_independent_source_review.json --review-sha 9762f0a210e58587e895ca76874282fe9e6c55118a825acbb60d6628c7b15248 --preceding-qualification-sha <ACTUAL_CLOSED_ID2_QUALIFIER_SHA256>
```

The owned service explicitly supplies all12 required environment keys, including both cudaMallocAsync aliases and the bytecode setting. Compute/COPY connections stay8. GPUs0–5 only; GPU6 untouched.

Caps:24CPU threads;160GiB host peak +32GiB reserve;8GiB Torch/card,9GiB card request +2GiB reserve;3600s timeout/10s stop;no ports;2GiB output quota/32GiB minimum free disk.

Require original410 dense +480 packed hashes/shapes/dtypes/strides exact, all six writer joins/alias release, four seals, every readonly view/backing released, exact natural terminal/ended lease. Any failure is saved; no retry.

| Closed CPU-dense reference | Seconds |
|---|---:|
| Coordinator preparation | 102.267894 |
| Main charged controller | 107.462627 |
| Writers launched → joined | 56.888302 |
| POSTSEAL hash | 34.889321 |
| Verified → backing release | 10.125915 |

Use the same labelled clocks for the new result; ROOT should also capture an outer start before invocation/end after return for full serialization cost. GPU-dense and parallel hashing are two changes; joint speedup does not isolate either contribution. No historical GPU repeat is needed.

Parent POSTSEAL hashes existing readonly views directly; worker numpy/tobytes copies remain. This source projection establishes no GPU byte parity, actual speed, fulltraining admission, fast32k or physical optimum.

[Exact command, gates, artifacts and source-linked reference costs](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_shared_frozen_GPU_dense_actual_launch_readiness_v1.json)
