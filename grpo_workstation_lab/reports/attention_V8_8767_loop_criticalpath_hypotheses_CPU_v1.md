# V8 attention: actual loop counts and a bounded graph hypothesis

2026-10-05 UTC; CPU source/closed-JSON audit only. No code, GPU, profiler, tensor payload or resource action. Counts below are **Python/SDPA operator calls and logical byte models**, not measured CUDA launch counts, bandwidth or an expected speedup.

## Closed observation

The strict global 8,767-token one-GPU component passed original forward/dQ/dK/dV bytes and the repeated-baseline control. Backward wall times were **9.788745 / 9.597495 / 9.780049 s** (baseline-before/candidate/baseline-after), approximately 1.9% less for the KV accumulator. Forward wall was **0.140536 / 0.139732 / 0.141171 s**. The timer includes pageable saved-tensor transfers and CPU accumulation, excludes initial input H2D/result inspection, and its CUDA-event interval can include stream idle time. Synthetic asymmetric BF16 inputs use the actual geometry; this is not a captured full-model attention state. [Closed raw result](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/KVACCUMULATOR8767BCB5090V1/rank_0_result.json), [actual timer boundary](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/kv_accumulator_attention_component_v1.py:100).

## Loop structure and actual shapes

V8 inherits V6's streamed forward. Query tiles are 1,024 tokens. Forward `_attend` processes **eight query heads per SDPA**: four SDPA operators per tile in both global `32Q/4KV/D512` and local `32Q/16KV/D256/window1024` attention. V8 backward processes **four query heads per VJP**: global uses one KV head and two four-Q contributions per KV; local uses two KV heads and one four-Q contribution. Both therefore execute eight VJPs per query tile. Each backward `_attend` contains one SDPA operator; autograd also launches casts, repeat reductions, concatenation/slicing and the attention backward. This is not a count of low-level kernels. [Streamed FW](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v6.py:15), [bounded inner operator](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v4.py:13), [original BWD](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_tiled_efficient_training_v8.py:28).

| Sequence | Query tiles | Global K spans | Local K spans | FW SDPA / BWD VJP counts |
| --- | --- | --- | --- | --- |
| 8,767 | Eight full tiles + tail **575** | 1,024, 2,048, …, 8,192, **8,767** | 1,024, seven × 2,047, **1,598** | **36 / 72**, each layout |
| 1,561 actual first-call length | Full 1,024 + tail **537** | 1,024, 1,561 | 1,024, 1,560 | **8 / 16**, each layout |

For the 8,767 tail, original backward GPU leaves are global **q `[1,4,575,512]` BF16**, k/v **`[1,1,8767,512]` FP32**, dy `[1,4,575,512]` BF16; local q/dy **`[1,4,575,256]` BF16**, k/v **`[1,2,1598,256]` FP32**. Global tail Boolean mask has **5,041,025** logical bytes; local tail mask **918,850**. Full local interior mask has **2,096,128** bytes; largest global full-tile mask **8,388,608**. Preserve actual strides as well as shape/dtype; no tail padding or mask rewrite is implied.

The source converts query to FP32 inside `_attend`, keeps K/V FP32, calls forced EFFICIENT SDPA, casts output to BF16 and concatenates pieces. Gradient outputs are **dQ BF16, dK/dV FP32** before original CPU accumulation. Casting dK/dV to BF16 before accumulation would change the algorithm. Full-forward FP32 K/V logical operands total **143,638,528 B global / 287,277,056 B local** at 8,767.

`repeat_kv` is expand→reshape. With one KV head, global repetition can remain a zero-head-stride view; a logical repeated footprint is **not proof of materialized storage**. Local multi-KV repetition can require a copy. The largest backward repeated K/V pair has logical extent **143,638,528 B global / 16,769,024 B local**; any backend clones/workspaces remain unmeasured. [Installed repeat implementation](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py:15).

## Why the KV traffic model did not predict wall reduction

At 8,767 global, the candidate reduces modeled FP32 KV D2H **1,495,236,608 → 143,638,528 B**, with **144 → 8 KV flushes**. Its measured readout confirms the prescribed eight flushes and **35,909,632 B** one-KV-block accumulator. It still executes all **72 VJPs** and all **72 dQ-to-CPU copies**, totaling a separate **287,277,056 B** logical dQ payload. Saved Q/K/V unpack and returned gradients each have **359,096,320 B** logical BF16 payload in this independent component. These are separate source models, not additional measured time or allocation sums. [Candidate loops](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/gemma_kv_accumulator_attention_v1.py:36).

Three concrete hypotheses remain:

1. FP32 attention/recomputed VJP and supporting operators dominate; removing only KV transfers then changes little.
2. The unchanged blocking dQ CPU destination continues draining the GPU stream once per inner VJP. The candidate does not create one long asynchronously queued GPU phase.
3. Mask generation, casts, repeated-head reductions and Python/autograd dispatch remain 72-fold. Larger device accumulation and changed traversal also add work/cache effects, so subtracting the two wall times does not isolate PCIe savings.

Only a narrow trace can discriminate these. Neither near-equal CUDA-event/wall intervals nor a busy utilization sample proves productive SM compute: both interval timers span required waits. There is no basis to claim that a 10× KV payload-model change should yield a 10× attention or training gain.

## Smallest faithful GPU-only graph discriminator

Use **one fixed-shape inner `_attend` plus its VJP**, retaining original operations, with q BF16, k/v FP32 and BF16 output cotangent on GPU. Return original q BF16 and KV FP32 gradients. Keep CPU dQ copy, CPU KV additions, saved-input unpack and final CPU casts/H2D **outside** capture/replay. The component's `save_on_cpu` context ends before `torch.autograd.grad` invokes the inner backward, so that observed boundary has no saved-tensor CPU hooks inside it. This does not automatically prove the full learner uses the same hook scope.

First discriminate one full global tile and the 575-token tail, then the local counterpart only if launch gaps matter. Graph identity must include exact device/profile, Q/K lengths and strides, head/group geometry, q/k starts, window and scaling. Captured buffers/returned gradients stay alive until the outer CPU consumer completes. Preserve reverse query/head contribution order. A graph key based only on query length is insufficient; global K prefixes differ, and local boundary/tail masks differ. CPU metadata is prepared once; no Python cache/publication side effect may be relied on during replay. [PyTorch capture constraints](https://docs.pytorch.org/docs/2.14/notes/cuda.html#cuda-graphs).

This is a source-supported **eligible segment**, not a capture pass or performance claim. Minimum later owned qualification is strict original forward/dQ/dK/dV bytes, actual graph capture/replay acceptance and buffer release, then a short trace showing reduced gaps. Preserve original fallback and do not integrate a graph merely because this geometry is statically expressible. The full144/32k/fresh-resume gates remain separate.
