# Hardware ceilings and an optimization target for this training path

CPU-only source and arithmetic study, 2026-10-05. Root owns the running CURRENT FAST2 job. No live device, process, service, operand or checkpoint access was performed. This report defines conditional performance roofs; it does not qualify a new implementation or predict the running job's finish.

## 1. Use the correct hardware roof

| Desktop GPU | SM / compute capability | Memory | Dense BF16, FP32 accumulation | CUDA FP32 | Dense TF32 | Device bandwidth |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 5090 | 170 / 12.0 | 32 GB GDDR7 | 209.5 TFLOP/s | 104.8 TFLOP/s | 104.8 TFLOP/s | 1,792 GB/s |
| RTX 4090 | 128 / 8.9 | 24 GB GDDR6X | 165.2 TFLOP/s | 82.6 TFLOP/s | 82.6 TFLOP/s | 1,008 GB/s |

These are NVIDIA boost-based dense rates. BF16 with FP32 accumulation must not be replaced by FP16 accumulation's 419/330.3 TFLOP/s or advertised sparse low-precision AI TOPS. W4 storage is not structured sparsity. These cards use GDDR, not HBM. [Blackwell Table 3, printed pp.46–48](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [Ada Appendix A](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), [official compute-capability table](https://developer.nvidia.com/cuda/gpus).

The selected three of each give a nominal aggregate BF16 roof of **1.1241 PFLOP/s** and device-bandwidth sum of **8.4 TB/s**. Neither sum is a single shared resource. For equal compute work followed by a rank barrier, the slower BF16 class instead caps useful aggregate throughput at **6 × 165.2 = 991.2 TFLOP/s**, even before other costs. The analogous equal-byte bandwidth roof is 6 × 1,008 GB/s. This is a derived equal-work illustration, not a measured rank bottleneck.

NVIDIA documents nominal PCIe x16 Gen5/Gen4 totals of 128/64 GB/s bidirectional, i.e. roughly **64/32 GB/s per direction**. Negotiated generation/lane width, protocol overhead, shared root-complex uplinks and host memory can lower payload bandwidth. Those values are not measured workstation H2D/D2H rates. [NVIDIA PCIe explanation](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).

## 2. Start from operation and byte counts

The saved layout has **60 decoder blocks**: 50 sliding and 10 global. The previously quoted 61 counts FSDP wrappers. There are 410 physical frozen projection tensors and 110 rank-32 q/v LoRA targets, totaling exactly **43,827,200 trainable elements**. Global K/V share storage; do not manufacture a separate global V projection. Dense shared storage is 58,573,455,360 bytes, original prepared packed storage 16,535,715,840 bytes. These are layout facts, not amounts transferred once per step.

For each actual projection invocation with M rows, input K, output N:

- Frozen linear mathematical work: `F_forward = 2 M N K`; eligible full dense input VJP: `F_dX = 2 M N K`. There is no frozen `dW` GEMM.
- LoRA rank r: two forward GEMMs cost `2 M r(K+N)`; four backward GEMMs cost `4 M r(K+N)` when all relevant gradients are required. Count checkpoint forward replays separately.
- Native Marlin computes `spec.group_shape`, then selects `output_slice`. Use the full group's N for each actual native call, including prompt/decode padding and repeated group calls. Do not count only the returned slice or infer call multiplicity from physical tensor count.
- A grouped original packed operand's q/scales layout occupies `9 N K / 16` bytes. Dense BF16 is `2 N K` bytes. Dequantization, address work and reduction require additional instructions.

The 31B label does not justify a generic `6 × parameters × tokens` training estimate. Frozen base has no weight gradient, nested checkpointing repeats forward work, shared K/V and grouped projections change counts, and audit/export/fresh calls are additional phases. Token/action totals alone do not determine FLOPs. Required fields are the exact scheduled per-call input lengths, each executed/padded GEMM shape, input-gradient eligibility and actual replay/call counts.

### Attention requires a different arithmetic roof

Original V8 receives BF16 tensors but forms FP32 attention inputs. The already pinned source audit identifies FastF32 Tensor Core GEMMs: three TF32 products with FP32 accumulation. Thus `F_physical_TF32 ≈ 3 × F_logical_GEMM` for that confirmed three-product path; logical GEMM throughput is at most the relevant TF32 roof divided by three. FP32 softmax, delta, masks, conversions and ordered CPU accumulation are separate costs. This does not authorize changing rounding, accumulation or dot mode. [Pinned local arithmetic audit](installed_torch_efficient_SDPA_FP32_D512_source_note_v1.json), [MMA operand/accumulator types](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma).

For one attention tile with batch B, query heads H, dimension D, query length M and key length L, one QK or PV product has logical work `2 B H D M L`. Forward has two such products; ordinary gradient products and score recomputation must be counted individually from the selected kernel. Masks do not automatically eliminate rectangular/tile-padded compute. Global layers use Q32/KV4/D512; sliding layers Q32/KV16/D256/window1024. Original backward query head tiles remain four, query tiles 1024 plus tail.

A confirmed four-CTA backward kernel can occupy at most four SMs at once. With uniform per-SM ceilings, `P_shape <= P_device × min(grid_CTA_count, SM_count)/SM_count`. For the conditional three-product FastF32 four-CTA case this gives logical matrix roofs around **0.822 TFLOP/s on 5090 / 0.860 TFLOP/s on 4090**, before warp, register or shared-memory restrictions. Four independent overlapping calls raise the active-SM bound to at most 16, not the entire GPU. These are derived shape ceilings; actual symbol/grid/overlap and instruction mix must agree with the saved trace. [Original head4/grid source note](V8_global_original_head4_two_stream_conditional_source_note_v1.json).

## 3. Per-phase lower bounds and the critical path

The Roofline model bounds attainable performance by the lesser of compute peak and bandwidth times operational intensity. Invert that relationship to bound time. [Original Roofline report, Williams/Waterman/Patterson](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf).

For a node v on device r, define separate physical operation classes and bytes:

```text
L_v = max(
  F_BF16 / P_BF16_r,
  F_TF32_physical / P_TF32_r,
  F_FP32_scalar / P_FP32_r,
  D_DRAM_mandatory / beta_DRAM_r,
  D_L2 / beta_L2_r,
  H2D_bytes / beta_H2D_r,
  D2H_bytes / beta_D2H_r,
  host_bytes / beta_host,
  file_bytes / beta_file
)
```

SFU/transcendental, atomic and launch/dependency limits need additional operation-specific bounds where they matter. A FLOP count cannot price an exponential accurately. Logical tensor bytes are not automatically DRAM traffic: cache-resident reuse and spills must be distinguished. Use mandatory/cold bytes for a theoretical floor and actual counters for an implementation estimate.

Create a dependency DAG with separate copy, kernel, CPU accumulation, collective, export and restore nodes. Then:

```text
L_cycle >= max(
  max_dependency_path sum(L_v along that path),
  max_resource total_work_on_resource / resource_peak,
  max_shared_link_cut transferred_bytes_across_cut / cut_bandwidth
)
```

A blocking CPU copy followed by its dependent accumulation is serial on that path. Independent compute and copy may overlap; summing every phase maximum double counts overlap, while taking one max for an entire serial pipeline discards real dependencies. Tensor instruction types share issue capacity: for a mixed-instruction estimate count issue/cycles on the shared unit, rather than assuming both precision peaks can be delivered simultaneously. Do not add maxima from different ranks as a measured complete cycle.

A measured sustained roof produces a **calibrated estimate**, not a universal mathematical lower bound. Published boost rates are a reference envelope: actual clocks can vary, and a purported absolute fastest time cannot be inferred from nominal peaks. A rigorous hardware bound would need the permitted clock envelope and exact admissible computation/traffic class.

## 4. Host staging and six-rank collectives

The CPU-backed VJP uses full BF16 `.to(device, non_blocking=False)` unless the existing lazy MLP cache supplies the operand. Host transfer count is therefore call/lifetime dependent. Shared host backing saves replication; it does not make six GPU copies free. Pageable staging and CPU preparation can add memory traffic and serial latency. Overlap needs valid independent dependencies and the applicable pinned-memory/copy-engine conditions. [CUDA transfer and overlap manual](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device).

Treat this workstation's stock no-P2P/SHM route as the established configuration, not a claim about every GeForce topology. NCCL SHM uses host memory when peer access is unavailable. Model both directional PCIe traffic and shared CPU/root-complex cuts; do not substitute GDDR bandwidth or an NVLink number. [NCCL SHM documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-shm-disable).

For an all-gather of total unsharded payload G over n ranks, each rank must obtain `(n-1)G/n` additional information. For ring accounting, all-gather or reduce-scatter sends and receives `(n-1)G/n` per rank; all-reduce has two phases. These are conditional algorithm byte models, not measured NCCL traffic or universal latency. Original handle padding, algorithms, dtype, group order, call count and barriers remain inputs. Ignore the 410 frozen projections only where the shared-host factory actually excludes them; retain remaining norms/root embedding/head parameters and LoRA handles. Counting only LoRA parameter bytes would omit communication.

At each synchronization round j, model `L_round_j >= max_r L_rank_rj` plus only collective work that is dependency-serial after readiness. The workload assignment minimizing compute time generally differs from that minimizing transfer or attention time. A 5090/4090 BF16 work ratio of 209.5/165.2 is a compute-only starting point, not authorization to reorder original reductions, selected tokens or objectives.

## 5. Concrete example, not a whole-model forecast

Three full MLP dense input-VJP operands at M1024, K5376, N21504 require **710,280,216,576 mathematical FLOPs** and **693,633,024 weight bytes**. Under the BF16-FP32 datasheet roofs the compute-only floors are **3.390 ms / 4.300 ms** for 5090/4090. A cold transfer of those weights at the rounded nominal PCIe x16 directional maxima alone has floors **10.838 ms / 21.676 ms**. These numbers exclude launch, pageable staging, dependency, allocator, non-GEMM and contention costs; a cached later chunk has a different transfer term. They are not measured timings or an achieved GPU bandwidth.

For a single cold GEMM, one simple minimum logical read/write model is `2(NK+MN+MK)` bytes for BF16 W/input/output, with no output read when beta=0. Reuse can move traffic to L2; multiple chunks cannot be priced as uniformly cold or uniformly cached without evidence. BF16 compute/DRAM ridge points from the specs are about **116.9 / 163.9 FLOPs per byte**. This explains why an adequate dense GEMM may be compute limited while its surrounding host-weight staging remains transfer limited; it does not identify the running workload's bottleneck.

## 6. Use the ceiling as the optimization target

1. Preserve the exact COMMON/raw-gradient/state gate. Build the per-phase ledger from existing saved trace metadata and exact source-bound invocation counts; keep CURRENT and initial BASE inputs separate.
2. For each critical node report `observed_time`, `conditional_L`, `observed_time/conditional_L`, and the dominant roof. Rank potential work by removable **critical-path** delay, not NVML utilization or advertised TOPS.
3. Calibrate shape-matched BF16 GEMMs, FastF32 attention, concurrent H2D/D2H, host backing reads and actual-sized NCCL collectives only in separately owned future probes. Pin clocks/settings and numerical mode. Record the all-six shared-link case as well as isolated bandwidth; no probe is launched by this report.
4. If mandatory transfer is near its roof, remove transfers/reuse operands before seeking another GEMM kernel. If a four-CTA attention loop leaves SMs unused, investigate proven independent-call concurrency within existing capacity and original ordered drains; changing head shape or accumulation needs new exact proof. If tensor throughput is near the shape roof, further launch fusion alone cannot produce arbitrary compute savings.
5. Use calibrated phase roofs to set the next practical target. The optimistic speedup cap is `reference_complete_time / L_cycle`, conditional on the same workload and timer. Whole-workload L_cycle and a numeric fastest-cycle target remain **unset**, rather than fabricated from 31B × token counts.

Needed measurements: actual per-rank/round shape and replay ledger; precise kernel symbols/grids/physical operation counts; DRAM/L2 bytes and spill traffic; sustained Tensor/SIMT/SFU rates; PCIe lane/generation plus single/all-six payload rates; host/NUMA cut bandwidth; exact FSDP collective payload/order/overlap; cold/warm setup/decompression/file hashing/export and fresh-restore dependencies. Nsight's sustained-rate, launch and roofline metrics distinguish active resources from mere residency. Profiling can perturb/cache/serialize work, so its collection is outside the accepted elapsed timer. [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts).

Rated 575/450 W TGP describes board power planning, not achieved compute, measured energy or a hard thermal-performance bound. This study makes no thermal, P2P patch, CURRENT result, production or new speed qualification claim.
