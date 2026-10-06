# Shared frozen preparation: source findings and one parallel option

CPU/source-only; no implementation, live query or tensor/model payload read. [Exact JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_shared_backing_parallel_preparation_source_analysis_v1.json) records source hashes and small metadata links.

## Current critical path

The preparation is already two overlapping branches: the owner decompresses **410 dense projections on CPU** while one child prepares **240 native groups on GPU0**. The owner then joins the child, releases writable views, seals both memfds, publishes READY and starts all six training workers. GPUs1–5 have no preparation assignment in this code. [launch_native_CURRENT_shared_MLP_stream_cycle_parent_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/launch_native_CURRENT_shared_MLP_stream_cycle_parent_v1.py:249), [launch_BASE_shared_host_cycle_parent_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/launch_BASE_shared_host_cycle_parent_v1.py:148), [shared_frozen_native_provider_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/shared_frozen_native_provider_v1.py:105).

`T_ready = T_setup + max(T_CPU_dense, T_GPU0_packed) + T_join_seal_READY`. Serial owner work inside each branch matters; this is not a serial sum of the two branches. The source does not prove which branch dominates.

The two shared regions contain **58,573,455,360 dense bytes +16,535,715,840 prepared bytes = 75,109,171,200 bytes (69.9509 GiB)**. There are no six private whole-model copies. Each training rank nevertheless hashes all410 dense views before factory construction: **351,440,732,160 logical bytes scanned across six ranks**. This later CPU/hash stage can keep GPUs idle too. [native_CURRENT_shared_MLP_stream_runtime_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/native_CURRENT_shared_MLP_stream_runtime_v1.py:154).

The unchanged native helper copies prepared q/scales to its CPU cache, and the provider copies the same GPU outputs to CPU again for backing publication. That is **33,071,431,680 logical D2H bytes**, plus16,535,715,840 H2D bytes, before CPU target copies and hashes. These are source operation counts, not measured physical traffic. [qat_actor_native_marlin_linear_v4.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py:16), [shared_frozen_native_provider_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/shared_frozen_native_provider_v1.py:105).

## What is actually timed

Saved dense/packed receipts and READY contain source/owner/hash identities, but **no preparation start/end clock**. Creator `start_ticks` identify process birth; they are not build completion clocks. File modification times were not used. Dedicated preparation seconds are therefore **unknown**.

The previous closed outer-MLP cycle charged **2893.007361s**, including admission, backing creation/release, update/export, repair gap and original fresh restore. Its ROOT parent launch command took **14.971483s**; that command can return while preparation continues. Neither number measures shared preparation alone. [Closed cycle](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1.json), [Launch clocks](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_CURRENT_outer_MLP_parent_launch_execution_v1.json).

## Smallest useful six-GPU proposal

First keep the original CPU dense creator and split only the unique prepared groups among six owned builders. Ten consecutive decoder layers per card gives exactly40 groups each and avoids duplicated packed work:

| Physical card | Model | Layers | Prepared groups | Dense keys if CPU work is also split | Packed output bytes |
|---|---|---|---:|---:|---:|
| 0 | RTX 5090 | 0–9 | 40 | 69 | 2,731,180,032 |
| 1 | RTX 5090 | 10–19 | 40 | 68 | 2,768,338,944 |
| 2 | RTX 4090 | 20–29 | 40 | 68 | 2,768,338,944 |
| 3 | RTX 4090 | 30–39 | 40 | 69 | 2,731,180,032 |
| 4 | RTX 4090 | 40–49 | 40 | 68 | 2,768,338,944 |
| 5 | RTX 5090 | 50–59 | 40 | 68 | 2,768,338,944 |

The assignments come from the [frozen layout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/RESUMBASESHAREDMLPSTREAM1/shared_backing_plan_v1.json), not measured card preparation rates. Contiguous ten-layer blocks balance output bytes closely and mix local/global layers. No6× throughput or optimal heterogeneous assignment is claimed.

The resulting barrier is `max(T_CPU_dense, max_i T_packed_i)`. If CPU dense conversion dominates, this packed-only change will not remove the startup bottleneck. The next narrow extension is six processes performing the **same CPU decompressor** plus each card's original GPU repack, writing only their assigned dense/packed ranges into the same owner-held memfds. No new GPU dense decoder or quantization arithmetic is needed. Installed decompression infers output dtype from BF16 scales before the existing BF16 cast. [base.py](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/compressors/pack_quantized/base.py:104), [forward.py](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/compressed_tensors/quantization/lifecycle/forward.py:77).

## Ownership, memory and required proof

Parent FD ownership/lifetime stays unchanged. New builders need exact per-card CUDA/PCI/NVML identity, actual PID/start/argv/source/cgroup/lease, disjoint exhaustive410/240 assignments and truthful per-writer receipts. Current guards explicitly authorize GPU0 only and require the dense creator to be the parent; those checks need a narrow new schema, not a misleading old receipt. The creator adapter currently permits only packed writes. [shared_frozen_native_provider_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/shared_frozen_native_provider_v1.py:105), [BASE_shared_host_cycle_common_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/BASE_shared_host_cycle_common_v1.py:135).

All writers must release Tensor/memoryview/mmap aliases and exit successfully before the parent applies allfour seals and publishes one READY. No training reader may attach sooner. The parent remains alive through saved contexts and waits for all readers before closing. [shared_frozen_memfd_backing_v1.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/shared_frozen_memfd_backing_v1.py:43), [shared_frozen_memfd_backing_v2.py](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/orchestration/shared_frozen_memfd_backing_v2.py:14).

The largest decoded BF16 projection is231,211,008 bytes; six retained projections alone are1,387,266,048 bytes. Each original native cache is capped306,561,024 bytes per process/device, but these terms do **not** bound unpack/repack temporaries, CUDA contexts/pools, source pagecache, imports or pinned copies. The existing whole-host160+32GiB and per-card caps must be measured during the new preparation, with no assumed headroom.

Admission requires exact raw BF16 hashes for all410 dense operands and exact q/scales hashes/shapes/dtypes/strides for all240 groups against the original build, including native global K-as-V duplication. Then preserve the full43827200-gradient/soleStep/export/AdamW/RNG/original-fresh gates. A startup-only byte proof does not promote a full model. Whole-long>8767 routing remains original before any new builder construction.

**Next action:** add labeled branch start/end and copy/hash/seal/join clocks on the next already intended owned run. Choose the single packed-only or full assigned-creator variant according to those measured branches; this report authorizes no additional run. Duplicate rank-wide dense rehashing is a separate storage-proof optimization and must not be removed silently.
