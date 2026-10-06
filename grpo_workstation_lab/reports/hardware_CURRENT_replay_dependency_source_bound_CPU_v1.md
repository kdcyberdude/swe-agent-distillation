# CURRENT replay and rank-dependency source bounds

Saved-source analysis only. No framework/training imports, tests, tensor payloads, GPU queries or source changes. Exact SHA256s and line spans are in the [JSON](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/hardware_CURRENT_replay_dependency_source_bound_CPU_v1.json). These are logical source terms, not measured GPU instruction counts or a complete-cycle minimum.

## Replay terms

The original update enables **nonreentrant checkpointing on all60 decoder blocks** ([original_update](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_serial_update_v1.py:306)). Q/V and every1024-token MLP chunk have additional checkpoints ([qv_checkpoint](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_qv_norm_policy_v1.py:16), [MLP_checkpoint](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py:15)). Shared storage, MLP weight caching and the eight-stream runtime preserve these wrappers.

Installed checkpoint rules hide inner saved tensors from the outer frame but save each inner frame's inputs to its parent. The outer decoder replay must reach the input of post-feedforward norm, hence the completed MLP/down result. It therefore repeats all preceding projection forwards; early stop may omit a later norm/residual suffix. A nested MLP replay executes gate/up/down again. Dense input VJPs execute once on the original graph.

`ctx.save_for_backward` sets `to_save`; it does **not** immediately invoke the checkpoint pack hook inside native forward. Saved variables are constructed after custom forward returns in the [pinned PyTorch primary implementation](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/torch/csrc/autograd/python_function.cpp#L1469). Thus saving a dense weight before the native call does not avoid that call during replay.

| Hook-on path | Native forward per projection region | Dense input VJP |
| --- | ---: | ---: |
| Q/physical V, each1024-token chunk | 3: direct + outer + inner | 1 |
| Gate/up/down, each1024-token chunk | 3: direct + outer + inner | 1 |
| K/O, full sequence | 2: direct + outer | 1 |

The table assumes one ordinary loss backward, enabled training/grad mode and installed early-stop defaults. It is a source derivation, pending actual invocation counters. No additional transformer forward is introduced by the native-score audit.

## First-layer correction

The earlier inventory subtracted first-layer Q/K/V VJPs because it assumed frozen embedding output had no gradient. Installed [installed_Transformers_checkpoint](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py:3164) instead enables an `embed_tokens` forward hook that calls `output.requires_grad_(True)` ([installed_Transformers_checkpoint](/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_utils.py:2140)). Gemma exposes that exact embedding. No active disable/detach was found. **Base parameters remain frozen**; this affects activation derivatives.

The current installed source therefore selects the hook-on table. Historical imported hook state was not recorded by this audit, and `modeling_utils.py` was not an explicit earlier CORE690 pin. The JSON keeps the no-hook branch: first Q/V inner replay may stop after LoRA saves, before native forward, and first Q/K/V dense VJPs disappear. Do not silently overwrite the earlier report or infer a training defect.

For144 scheduled cases, S=715,985 decoder tokens and sumC=772 chunks:

| Hook-on logical source subtotal | Value |
| --- | ---: |
| Native FW calls: `870*sumC+240*cases` | 706,200 |
| Direct calls before replay | 241,160 |
| Native matrix FW | 216.152661138 PFLOPs |
| Frozen dense input VJP | 41.937715436 PFLOPs |
| Native + dense VJP + full LoRA FW/BW + selected head FW/replay/VJP | 258.812093445 PFLOPs |

The earlier **118.557355 PFLOP** table excluded decoder/nested replay. Hook-on first-layer correction adds 0.126128467 PFLOPs dense VJP and 0.000492689 PFLOPs LoRA backward. Norm/SFU, activation offload, actual padding/dequant work, communication, build/export/fresh and teardown remain outside these dot counts.

Attention repeats its original direct forward during outer replay; its head4 inner forward/VJP runs once during actual attention backward. Eight streams change overlap and ordered draining, not this arithmetic. The nominal rectangle envelope becomes 20.734205268 logical FP32 PFLOPs. Actual FastF32 instruction/padded work remains a separate trace-dependent term.

## Every-round synchronization, not only final reduction

The actual flat schedule is `index=round*6+rank`,24 rounds, including four2-token zero-advantage dummy graphs. It does not use the optional length-bucket schedule. Each round calls [native_loss_backward](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/resum_grpo_training_native_value_v1.py:154): full loss forward, scalar finite-loss MIN all-reduce and host `.item()`, then backward. There are **24 pre-backward collective joins /144 rank participations** ([resum_core](/home/kd/Desktop/proj/gemma_swe/benchmarks/resum_training.py:1387)).

FSDP defaults keep `reduce_grads=True`, `reshard_after_backward=True`, and `is_last_backward=True`. They reduce trainable gradients on each backward and order the compute stream after reduction events; the optimizer still steps once after24 rounds. Frozen shared410 weights are excluded, but trainable layer collectives remain. Checkpoint replay reuses already-unsharded parameters, so FW3x does not mean gather3x.

There is **no explicit complete post-round barrier**. The coarse dependencies are:

```text
F(r,q) -> J(q): all ranks loss ready -> B(r,q) -> F(r,q+1)
J(0) >= max_r f(r,0)
J(q+1) >= J(q) + max_r [b(r,q)+f(r,q+1)]
end >= J(23) + max_r b(r,23)
```

Per-layer FSDP and stream/CPU-drain dependencies add constraints. `sum_round max_rank(FW+BW)` is a synchronized-round model, not an unconditional bound from this source: differently skewed rank forwards/backwards can overlap across joins. An attained calibration rate substituted into these formulas yields a target model, not a physical upper rate.

## Concrete next term

The current source duplicates each full fused gate/up native FW. Paired-FW reuse removes **19.865234 PFLOPs direct**, potentially **59.595701 PFLOPs across three MLP passes** if the replay model is confirmed. It remains an unadmitted full-model change despite its isolated component evidence. No replay-policy or cache modification is made here.

The smallest verification is to use existing closed counters where available: expected attention eligible forwards/backwards are2880/1440 perrank under direct+outer replay, excluding separately scoped extra work. ROOT can bind actual checkpoint/input-gradient state and obtain native-call/collective phase deltas in a later bounded trace. Physical tile/instruction counts, DMA/offload extents, communication overlap and complete phase dependency costs remain unknown; this report does not invent a whole-cycle minimum or new32k qualification.
