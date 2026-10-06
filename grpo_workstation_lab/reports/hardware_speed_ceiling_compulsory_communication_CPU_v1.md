# Communication floor for the controlled six-rank update

CPU-only source accounting, 2026-10-05. This supplements the [compute and staging roofline](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_roofline_training_speed_ceiling_CPU_v1.md). It uses saved ROOT observations and installed source; it performs no hardware queries or model/checkpoint reads. The running CURRENT candidate has no result qualification from this report.

## What is established

ROOT's saved observation identifies all six project GPUs on **PCIe Gen4 x16**, including the three 5090s whose device supports Gen5 but whose host link is Gen4. GPU 6 is excluded. The stock driver exposes no CUDA peer access for the sampled same-generation or mixed pairs. Both six-rank NCCL controls actually selected `SHM/direct/direct` connections and passed correctness. Per-operation algorithm/protocol was not logged. [Saved stock measurements](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_actual_stock_empirical_readout_v1.md).

Gen4 x16 provides a **31.507692 GB/s directional encoding ceiling**: `16 GT/s × 16 lanes × 128/130 ÷ 8`. Transaction overhead, DMA, shared upstream links and host memory reduce payload throughput. Sending and receiving can overlap; the two directions must not be added into a single directional rate. [PCI-SIG speeds and encoding, slide 4](https://pcisig.com/sites/default/files/files/PCIe_Specification_Webinar_Rev%206_FINAL_0.pdf).

## Source-derived payload inventory

The original factory converts parameters to BF16, wraps all 60 decoder layers with six-rank FSDP and ignores the tied embedding/head at the root. The shared factory additionally ignores exactly **410 frozen dense projection weights** at each owning layer; it retains the original LoRA sharding and reduction.

| Payload | Logical full bytes | Padded full collective bytes |
| --- | ---: | ---: |
| 220 LoRA tensors, 43,827,200 elements | 87,654,400 | **92,405,760** |
| 410 original frozen BF16 projections | 58,573,455,360 | **58,578,401,280** |

The padding is consequential: default `Shard(0)` stores each shard at the first chunk's padded size. A rank-32 LoRA A matrix therefore has 36 rows in the six-rank communication buffer, although its logical row count stays 32. Local layers carry 1,560,960 LoRA bytes each; global layers carry 1,435,776. Both all-gather and reduce-scatter use padded buffers. The default reduction dtype resolves to the BF16 gradient dtype; the diagnostic FP32 gradient copy and the BF16 GEMM accumulation flag do not make NCCL wire gradients FP32.

The controlled CURRENT group has **24 scheduled rounds per rank**, including the original two-token padding for ranks with 23 real calls. Each round runs one policy forward followed by backward. Default non-root FSDP resharding implies one layer all-gather before forward and another before backward, then one reduce-scatter of trainable gradients. Thus the source inventory is **2,880 layer all-gathers and 1,440 layer reduce-scatters per rank**, or 48 gather and 24 reduction traversals of the totals above. Nested checkpoint replay is not multiplied into another full gather traversal: the installed hooks reuse already unsharded parameters. These are source-derived counts, not a measured collective trace.

Remaining frozen norms/scalars, root communication, finite-loss/norm checks, audit forward calls, initialization, export and fresh restore are excluded from this lower-bound inventory. The CPU dense provider's input-VJP H2D copies remain mandatory where used and belong to the separate staging ledger. Excluding these costs makes the bound optimistic.

## Ideal port bounds and measured illustrations

An all-gather of full padded bytes `G` across six ranks requires each rank to obtain `5G/6` remote bytes. LoRA's 48 gather traversals require **3,696,230,400 ingress bytes per rank**, giving a physical port floor of **0.117312 s**. A balanced ring reduction adds 1,848,115,200 bytes per rank in each direction. The combined gather/reduction port-volume illustration is **0.175968 s** at the encoding ceiling. This assumes GPU point-to-point reductions without compression/offload; actual topology cuts, communication dependencies, kernels and host copies can increase it. It does not sum ingress and egress into a false serial bound. [NVIDIA collective bandwidth accounting](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md).

For the original baseline, the frozen dense gather ingress alone is about **2.343 TB per rank**, with a corresponding ideal floor of **74.367111 s** for the 24-round backward section. The shared candidate removes those particular FSDP gathers, while adding/retaining explicit dense host staging. This is a change in required communication, not evidence of measured communication time or a new overall speedup.

The saved 67,108,860-byte six-rank stock control has median worst-rank all-gather **18.0933 ms** and reduce-scatter **6.4425 ms**. These correspond to algorithm rates **3.7090 / 10.4166 GB/s**, or NCCL's normalized bus rates **3.0909 / 8.6805 GB/s**. Extending those rates linearly gives **1.409 s** for LoRA's traversals and **759.492 s** for the baseline projection-plus-LoRA traversals. These are illustrative estimates only: the original layer gathers are roughly 1 GB, candidate LoRA gathers roughly 1.5 MB, and the controls have different sizes, unlogged algorithms and 36–48 ms outliers. They are neither a hardware lower bound nor an actual model trace. Small stock collectives have roughly 35–37 µs synchronized host-wall latency; launch/dependency cost cannot be inferred solely from byte volume.

## Implication for the next speed target

The original dense FSDP traffic is large enough to merit removing redundant gathers, as the shared factory does. The surviving LoRA collective volume alone cannot supply an honest fastest-cycle target: attention shape utilization, ordered CPU drains, dense H2D reuse, shared-memory cuts and complete-cycle setup/export/restore still need their own critical-path accounting. Compare observed phase time with a bound for the same shapes and dependencies; do not divide the whole cycle by this deliberately incomplete communication floor.

Patched P2P could change the collective transport and host round trips. It does not remove CPU-backed dense input-VJP transfers or attention arithmetic. Its value remains unmeasured here: no patched module has been loaded, and the saved translated IOMMU configuration plus unrelated/display GPU clients still require an approved maintenance window before testing. No driver or boot changes are authorized by this report.

[Exact arithmetic, source pins and exclusions](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_speed_ceiling_compulsory_communication_CPU_v1.json).
