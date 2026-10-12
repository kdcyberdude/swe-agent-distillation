# Current local gQ: profile before splitting

The old ATen `num_splits_key` candidate cannot bind the current centered-BF16 fused-pack VJP. It targets stock FP32 global D512 efficient-attention backward; the current local D256/window1024 path uses explicit BF16-input, FP32-output GEMMs. No split candidate is prepared or proposed for dispatch.

For original example4, T1627/GQA2/Q32/KV16, the two query chunks give gQ `(M,N,K)=(2048,256,1024)` and `(1206,256,1626)`. Each has two dS planes and sixteen sequential KV groups: **64 gQ GEMMs per local layer**. The dS planes are contiguous; K is a slice of the actual parent tensor. Its parent stride needs the captured metadata. The retained operation reloads contiguous snapshots, so its K matrix stride is `(256,1)`; this may differ from the live source layout.

| Assumed output tile M×N | First / second chunk CTAs |
|---|---:|
| 128×128 | 32 / 20 |
| 128×64 | 64 / 40 |
| 64×64 | 128 / 76 |
| 64×32 | 256 / 152 |
| 32×32 | 512 / 304 |

These are geometric scenarios, **not observed cuBLAS tiles, grids or occupancy**. RTX4090 has128 SMs and RTX5090 has170 SMs ([NVIDIA architecture table1](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)). The actual vendor route may already split K or use enough CTAs. Source does not resolve this.

A hypothetical batched split4/8 would expose parallel partial matrices; a sequential Python split loop would not. First-chunk two-plane FP32 partials alone occupy16/32 MiB; second-chunk partials occupy9.422/18.844 MiB. Their minimum write-plus-fan-in-read traffic is twice those sizes. Packing two A planes can add8/7.655 MiB; padding K1626 to1664 adds2.337% MACs. Smaller K, extra copies, allocations and FP32 fan-in can lose efficiency. Splitting also changes reduction order: the same represented-input FP32 reference and significant-outlier checks remain necessary; gK/gV and every group/chunk contribution must remain intact.

The retained b509 forward-only instrumented Adam1 profile attributes7.247% of rank4's6.471 s host ROI to all centered-attention backward; gQ's subset is unknown. This overlapping source-family union is neither a removable critical-path bound nor the current placement/replay19.796% sustained route. It establishes no current10% update opportunity. Reaching25% from19.796% would require about20.82% time reduction at unchanged useful work.

The default-off `profile-scope-v1.py` adds one exact diagnostic record-function scope around current gQ, including M/N/K/head/chunk and actual operand strides. Its whole-source inverse preserves all arithmetic and lifetimes. Next root-permitted screen: reuse the newly captured layer0/1 Q/K/V/gO and the current reference packet; one warmup and one captured current-GF VJP per layer, collecting exact kernel names, CUDA durations, grids and correlation within gQ. Proposed limits: CPU1/RAM4GiB/GPU allocator4GiB/120s, one≤384MiB snapshot pass, trace≤16MiB/report≤1MiB. Current operation pins GPU4/5; another GPU needs fresh explicit authority. Source, capture/runtime closure, payload read, profiler quota/backend and actual-grid joins remain held. Instrumented results cannot promote sustained gain or quality.
