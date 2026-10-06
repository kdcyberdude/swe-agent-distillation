# Conditional CTA capacity: 32, 48 and 64 streams

**Finding:** 32 streams can request 128 CTAs of the observed four-CTA backward kernel. That can cover the 4090's 128 SMs in principle, but only **75.3%** of the 5090's 170 SMs. **48 streams are the smallest of these proposed counts that can cover 170 SMs; 64 adds no higher resident-CTA bound.** Scheduling, memory and the full-cycle critical path can still prevent a gain.

## Resource bound

The saved ROOT kernel projection reports grid `[1,4,1]`, block `[128,1,1]`, four warps, 226 registers/thread and 67,840 shared-memory bytes. The register count is directly attested for one 4090 kernel; cross-card conclusions here condition on the matching shared-memory footprint. Strict determinism sets one key split, and the pinned launch grid is split × heads × batch. See the [pinned launcher](https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/attention_backward.cu) and [kernel grid](https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_backward.h).

Two CTAs require 135,680 shared-memory bytes, exceeding both Ada's 100 KiB and CC12.0 Blackwell's 128 KiB per-SM maxima. Thus this selected kernel can have **at most one CTA per SM**. Nominal registers allow two before rounding, so shared memory is the tighter bound. Carveout and allocation overhead can reduce capacity further. NVIDIA documents these limits in the [Ada guide](https://docs.nvidia.com/cuda/ada-tuning-guide/#occupancy) and [Blackwell CUDA13.0.2 guide](https://docs.nvidia.com/cuda/archive/13.0.2/blackwell-tuning-guide/index.html#occupancy). Invalid profiler occupancy estimates were excluded.

| Streams | Requested CTAs, at most | 5090 resident CTAs / possible SM coverage | 4090 resident CTAs / possible SM coverage | Global first-queue nominal payload + shared Q base |
|---:|---:|---:|---:|---:|
|32|128|128 / 75.3%|128 / 100%|2.338 GiB|
|48|192|170 / 100%|128 / 100%|3.025 GiB|
|64|256|170 / 100%|128 / 100%|3.463 GiB|

These are **conditional upper bounds**, not measured active SMs or occupancy. The selected CTA has four resident warps against a documented48-warp maximum: at most8.33% selected-kernel warp occupancy on an occupied SM. This does not price physical instruction throughput or MFU. Activity-interval overlap counts launches, not resident CTAs. The `170/128` capacity ratio is not a predicted speedup, and no90% calibrated-throughput target follows from this table.

## Finite work, FIFO and memory

Original global/local8767 backward each has **72 inner calls**: eight four-head groups × nine query tiles. The last query tile has575 tokens. At length S there are `8*ceil(S/1024)` calls; S≤4096 has at most32, so 48/64 cannot increase finite call concurrency there. Global key prefixes shrink with reverse traversal; local spans are bounded by `T+1023`. Unequal calls and FIFO drains prevent an equal-wave timing model.

The oldest packet waits for its event, copies dQ/dK/dV to CPU, performs original ordered FP32 adds, then releases references. More queued calls do not eliminate producer waits, copy bandwidth, CPU drains or other full-model dependencies. Every event/stream lifetime and exception fence must remain intact.

The memory column counts only visible output/dQ/k/v/dK/dV bytes for the first C packets, plus the shared full query base once. Global packet bytes are `8192*(T+L)`; local are `4096*T+8192*L`. The matching local nominal totals are0.717,1.030 and1.342 GiB. **These are not physical storage upper bounds.** Masks, repeated KV, FP32Q, other full input/output bases, autograd/kernel scratch and allocator retention are omitted. An earlier q view retained a full287,277,056-byte base despite its small tail shape; strides and aliasing matter. The new32 profile did not observe a pending-pointer census.

The closed joint mixed component measured global peak allocated **3.403 GiB** and peak reserved **8.34375 GiB**. That is measured32-component evidence, not48/64 or full-model capacity. Its12 GiB diagnostic budget and existing full-training/long-path admission do not transfer automatically. [Closed joint component](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/V8MIXEDCONNECTIONSSIXASYNCV1/root_actual_component_closed_v1.json) · [storage/stride evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/V8_eight_stream_fixed_six_storage_and_physics_addendum_v1.json).

## One next decision

First use the **closed full mixed-cycle** correctness, memory and charged-wall result; it was still pending when this task was assigned. If it fails, isolate the failure. If the4090 remains critical, or5090 global attention is immaterial, stop increasing stream counts:32 already supplies enough CTAs in principle for the4090.

If the full result instead shows material5090 global-attention time and earned memory headroom, propose **one C32 → C48 → C32 original-global8767 component on a5090**, with compute connections8/COPY8, identical allocator/COMMON/inputs, one timed FW/VJP per arm and one untimedC48 summary. Require strict full FW/dQ/dK/dV bytes, ordered drains,48 distinct stable handles, every producer/event/reference lifetime and all48 failure fences, plus actual allocated/reserved/device-free bounds. Stop if this bounded test gives no useful gain or fails its cap.48 reaches the possible170-SM capacity;64 would add memory without a higher resident-CTA bound.

The prior cold connections controls changed4090 selected activity overlap8→32 and reduced global backward time34.4–39.9%; on5090 overlap stayed32 while connections32 slowed it17.6–27.4%. This supports retaining the measured per-card connection choice, not another connections sweep. [Controls readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_connections_three_controls_CPU_readout_v1.json).

This report implements or launches nothing. A future component result would not qualify full training,32768, production or quality. The [JSON companion](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_V8_global_CTA_capacity_matched_target_CPU_analysis_v1.json) pins15 source/small-metadata inputs and records exact formulas and per-card scalar measurements; nested tensors/operators/traces were not opened.
