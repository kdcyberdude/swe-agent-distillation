# Actual host ceilings and the next calibration

CPU-only additive plan. The nominal-spec report remains preserved. ROOT supplied one passive hardware snapshot and corrected token-free CURRENT operation shapes. No new hardware query, GPU work, model data or clock change was performed.

## 1. Bind the roof to this host

All selected GPU0–5 links negotiated **Gen4 x16**, including the three 5090s. Therefore the nominal rounded directional PCIe envelope here is **32 GB/s per card**, before payload overhead and shared host/root-complex cuts. The earlier 64 GB/s 5090 example described its Gen5 specification, not this host. The saved mapping is 5090 on GPU0/1/5 and 4090 on GPU2/3/4. [Saved ROOT inventory](ROOT_hardware_roofline_passive_inventory_v1.json), [NVIDIA PCIe specification explanation](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).

The actual sampled SM clocks exceed datasheet boost. Use the architecture throughput of **512 dense BF16-with-FP32-accumulation FLOPs/SM/cycle**, and 256 TF32 or CUDA FP32 FLOPs/SM/cycle, to define the clock-dependent reference roof. These are dense arithmetic rates; no sparse-AI credit applies. [Blackwell Table3](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf), [Ada architecture](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf).

```text
P_BF16_r(f) = SM_r * 512 * f_hz
P_TF32_r(f) = P_CUDA_FP32_r(f) = SM_r * 256 * f_hz
```

| GPU | Model / SM | Sample SM MHz | Sample-clock BF16 TF/s | Reported max SM MHz | Conditional max-clock BF16 TF/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | RTX 5090 / 170 | 2910 | 253.286400 | 3135 | 272.870400 |
| 1 | RTX 5090 / 170 | 2895 | 251.980800 | 3090 | 268.953600 |
| 2 | RTX 4090 / 128 | 2775 | 181.862400 | 3120 | 204.472320 |
| 3 | RTX 4090 / 128 | 2730 | 178.913280 | 3135 | 205.455360 |
| 4 | RTX 4090 / 128 | 2685 | 175.964160 | 3135 | 205.455360 |
| 5 | RTX 5090 / 170 | 2947 | 256.506880 | 3135 | 272.870400 |

The sample is one live instant, not a sustained average. The reported firmware maximum is a **conditional configuration envelope**, not a universal physical limit or promise that workload clocks reach it. Changing firmware, clock limits or overclock settings changes that envelope. Power limits of600 W on these5090s and450 W on4090s are planning metadata, not a measured thermal bound. Memory clock values are retained as evidence; this note does not infer GDDR payload bandwidth from ambiguous clock-reporting units. The original1792/1008 GB/s specification rates remain nominal references until device traffic is calibrated.

At the negotiated rounded Gen4 limit, cold staging of the three MLP weights (693,633,024 bytes) has a PCIe-only time floor of **21.676032 ms on either GPU type**. This is conditional arithmetic, excludes overhead/contention, and does not price cache hits. The single CPU is Threadripper PRO7965WX,24 cores/48threads, one reportedNUMA node. Shared host bandwidth and PCIe root cuts still need measurement.

## 2. Define the target as a function

For admissible clock envelopes f, exact operation counts F, mandatory traffic D, capacities beta and the unchanged execution dependency graph G:

```text
L_v(theta) = max(
  F_BF16 / P_BF16_r(f), F_TF32_physical / P_TF32_r(f),
  F_FP32 / P_FP32_r(f), D_DRAM / beta_DRAM_r,
  H2D / beta_H2D_r, D2H / beta_D2H_r, CPU_or_collective_cut_bounds)
T_min(theta,G) = max(longest_dependency_path sum(L_v),
                     total_resource_work / capacity,
                     mandatory_shared_cut_bytes / cut_capacity)
```

A calibrated practical target replaces ideal roofs by **measured sustained, shape-matched rates** and includes unavoidable CPU/setup/export/fresh dependencies. That practical estimate is not a universal fastest time. Full-card peaks cannot be assigned to four-CTA attention launches: for a confirmed four-CTA kernel, at most four SMs contribute at once; FastF32 also spends three TF32 products per logical matrix product. ORIGINAL ordered CPU drains and collective rank readiness remain edges in G. Overlapping independent calls may change G but cannot remove their operations or relax exact byte/order gates. [Roofline paper](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf).

CURRENT has144 scheduled calls:140 real plus four genuine zero-advantage two-token padding calls. The corrected full transformer input sum is **715,985 tokens**, not715,841; selecting hidden[position-1] does not trim the decoder input. There are48,238 real action tokens. Audit reuses saved native scores and adds **no transformer forward**. Projection/LoRA/attention arithmetic must use the source-counted mandatory paths; nested checkpoint early-stop replay multiplicities remain separate until witnessed. [Corrected ROOT shape receipt](ROOT_CURRENT_group5_token_free_operation_shapes_v2.json).

## 3. Minimal synthetic calibration, after the active cycle

[hardware_roofline_microbench_v1.py](../adapters/hardware_roofline_microbench_v1.py) is default CPU-dry and imports Torch only after explicit execution prerequisites. ROOT must run it inside a separately owned probe after the active cycle closes; the leaf acquires no lease and provides no admission on its own. It reads no model operands and changes no clocks.

- One visible, exact physical GPU0–5; originalCOMMON deterministic algorithms, CUBLAS4096:8, TF32off, BF16 reduced-precision reductionoff. CUDA event and host enqueue/completion timers are reported separately.
- Dense BF16 output GEMMs: a large8192-square reference and the actual1024-row MLP VJP orientations. FP32 accumulation is the requested arithmetic mode; selected PyTorch/cuBLAS kernel identity still needs a trace if backend-specific attribution is required.
- Devicecopy uses two512MiB buffers, larger than the selected GPUs' L2. Rate is labeled logical read-plus-write bytes, **not counter-measured DRAM traffic**.
- Pinned H2D and D2H each transfer512MiB separately. Preallocated/touched host and device buffers remove allocation from timed copies. The actual model uses pageable blocking staging in places, so this pinned number is an optimistic transfer roof, not its current rate.
- Three warmups and ten timed calls per shape/phase; preserve every sample and median. Maximum pinned host512MiB; configured Torch reserved-device cap4GiB plus caller-owned1GiB context reserve. Large device buffers are released between phases. This cap is not an existing training-capacity qualification.

Root should run cards concurrently only inside a planned all-six owned probe when calibrating shared-link contention; isolated PCIe rates must not be summed into a host bandwidth. Collect passive averaged SM clocks/settings outside the event timing and distinguish warm steady-state from cold context/setup. This small leaf intentionally omits attention, NCCL, multi-GPU launching and operator-counter collection: reuse the owned attention/NCCL diagnostics for those roofs. No clock/power setting or P2P patch is proposed. [CUDA transfer/overlap manual](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device).

CPU preparation checks verify default execution cannot import Torch, invalid physicalGPU/COMMON settings refuse before import, and synthetic byte bounds. No empirical roof, CURRENT result, speed qualification, guaranteed100% roof utilization or finish ETA is claimed.
