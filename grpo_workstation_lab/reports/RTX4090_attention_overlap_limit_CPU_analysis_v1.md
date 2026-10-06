# RTX 4090 attention: why 32 streams still overlap only 8 kernels

## What the saved run proves

The [closed overlap readout](ROOT_V8_8_vs_32_overlap_CPU_readout_v1.json) shows all three 4090s using 32 distinct backward streams but reaching at most 8 selected kernel activity intervals at once. All three 5090s reached 32 in the global case. These intervals are profiler activities, not measured resident CTAs or SM occupancy. Separate single B/C/B timings show 4090 global backward taking 0.55–2.91% longer with 32 streams; 5090 global took 45.92–49.80% less time. One triplet gives no statistical confidence interval.

The exact kernel is `fmha_cutlassB_f32_aligned_64x64_k65536_sm80`, with grid `(1,4,1)` and block `(128,1,1)`. ROOT extracted **226 registers/thread and 67,840 shared-memory bytes** from the exact saved rank 2/global operator summary. This report preserves its SHA reference; the peer did not reopen operator summaries or raw traces. Occupancy-estimator fields, including its invalid zero-block result, were ignored.

## Most useful hypothesis

**Eight CUDA work queues may be serializing the 32 streams.** CUDA 13.0 documents a default of 8 compute/copy connections. Later NVIDIA documentation explains that mapping independent streams to one queue can create false dependencies. [CUDA 13.0 environment table](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#cuda-environment-variables), [work queue explanation](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/05-appendices/environment-variables.html#cuda-device-max-connections).

The saved manifest sets neither `CUDA_DEVICE_MAX_CONNECTIONS` nor `CUDA_DEVICE_MAX_COPY_CONNECTIONS`; rank receipts record allocator settings only. The launcher uses a user service and does not clear its inherited environment. Therefore, **the old effective settings are unknown**. ROOT observed both absent in a different current eight+MLP coordinator; this cannot attest the old 32-stream context. The 5090 contrast also prevents treating the documented default as a proven universal explanation.

## What kernel resources explain

Pinned Torch source gives 4 warps/128 threads, launch bounds `(128,2)`, one deterministic key split and the no-preload shared-storage branch. The launcher requests `sizeof(SharedStorage)` dynamic bytes. [Exact kernel source](https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h), [exact launcher](https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/attention_backward.cu).

Ada has 100 KiB shared memory and 64K 32-bit registers per SM. This shared footprint exceeds half the SM capacity, so it allows at most **one such CTA per SM**. Nominal registers are 226×128=28,928 per block before allocation rounding. [Ada resource limits](https://docs.nvidia.com/cuda/ada-tuning-guide/#occupancy).

That packing limit does **not** establish a device-wide 8-kernel limit. 32 original four-CTA grids could distribute 128 blocks across the 4090’s 128 SMs if all are ready and scheduled. CUDA lists 128 resident grids as the architecture maximum, far above 8. Actual scheduling, active warps and shared carveout remain unmeasured. [CUDA technical specifications](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-programming-guide/index.html#features-and-technical-specifications).

Host submission, oldest-event FIFO drains, producer waits and asynchronous-allocator reuse dependencies remain alternatives. Their causal contribution is unknown; no dependency edge was measured in this CPU analysis. The `Sm80` template spelling also does not identify the loaded binary target or justify rebuilding Torch.

## One bounded discriminator

After the current full cycle closes, ROOT can admit **one free owned 4090** and compare fresh-process **compute connections 8→32→8**, holding **copy connections 8** and **stream count 32** fixed. Keep the exact global 8767 inputs, arithmetic, FIFO order, deterministic flags, allocator and 12 GiB diagnostic cap. Set and record both connection variables before Torch/CUDA. This is a new controlled intervention, not a reconstruction of the unspecified old environment.

Run one timed FW/backward per arm after identical warmup, with one untimed profile per arm. Require original full FW/dQ/dK/dV byte equality, all 32 handles/drains/fences and the memory cap. If only the 32-connection arm exceeds 8 overlaps and the final control recovers, queue aliasing gains causal support. If it does not, preserve that negative result and inspect the existing dependency/allocator evidence. Neither result alone qualifies whole-model speed, production use or optimized 32768.

**No GPU work, runtime queries, source changes or driver changes were performed or authorized by this report.** Exact small metadata/source hashes and the prospective protocol are in the [JSON companion](RTX4090_attention_overlap_limit_CPU_analysis_v1.json).
