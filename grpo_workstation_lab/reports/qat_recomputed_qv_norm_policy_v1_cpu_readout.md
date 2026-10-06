# Nested q/v and q-normalization checkpoints: CPU candidate

## Observed memory gap

[The pinned original-wrapper probe](../experiments/QATQVNORMBACKWARDMEMORYCPU1.json) exercises original rank32/alpha64 q/v LoRA and q-normalization chunks under installed nonreentrant checkpointing. Base and inputs are synthetic BF16 CPU tensors; adapter matrices are FP32. The CPU storage context exits before backward, matching the updater. Four no-gradient controls and eight backward cases pass, including finite nonzero LoRA/input gradients and absent frozen-parameter gradients. The actual CPU offload hook packs only during forward.

At length 129/chunk 16, q/v LoRA's forward peak is 16512 bytes; recomputation/backward reaches 45248/47712. Q-normalization has the same forward peak, with recomputation/backward 40384/38752. The recorded shapes show FP32 intermediates retained across chunks. These are weak-reference observations of operator-visible storage, not allocator or CUDA peaks; native-only allocations may be omitted. LoRA parameter-gradient buffers are counted when visible, while frozen parameters, inputs and upstream gradients are excluded.

## Candidate and correctness

[New opt-in factory component](../adapters/qat_recomputed_qv_norm_policy_v1.py) adds deterministic per-chunk nonreentrant checkpoints to q/v LoRA and q-normalization on top of the frozen nested MLP candidate. It calls original functions with the original parameters and preserves state keys. Gradient-enabled LoRA chunks checkpoint even with frozen inputs, supporting the first layer's trainable zero adapter. Frozen q-normalization checkpoints only when input gradients are required. No-grad paths call original functions directly. RNG preservation is disabled only around these deterministic formulas; attention/masks/rotary and the objective remain unchanged.

[Four CPU checks](../tests/test_qat_recomputed_qv_norm_policy_v1.py) passed on the first attempt in 0.591 seconds:

- Actual 60-layer meta conversion preserves parameter identities/state keys, tied head, rank32/alpha64 and original projection/norm functions, while retaining the nested MLP component. Double application rejects an unexpected type.
- Float32/BF16 zero-B LoRA matches exact outputs, all adapter gradients and applicable input gradients, with both frozen and differentiable inputs and both default/CPU storage contexts. B gradients are nonzero and A gradients remain zero at the zero-B initialization; frozen base has no gradient. No-grad outputs match exactly.
- Float32/BF16 q-normalization outputs and nested-checkpoint input gradients match exactly under both storage contexts. Frozen norm weights have no gradient and no-grad outputs match exactly.
- Actual signed segmented loss on a synthetic two-layer policy, with either float32 or BF16 frozen base and FP32 LoRA, preserves exact loss and all adapter gradients. Both models use layer checkpoints and CPU storage; both advantage signs produce finite nonzero adapter gradients and no frozen-base gradients. CPU math substitutes for the efficient CUDA attention primitive.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_recomputed_qv_norm_policy_v1 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_qv_norm_backward_memory_cpu_v1.py --write
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_recomputed_qv_norm_memory_cpu_v1.py --write
```

All commands exited 0; no failed attempt was recorded for this component.

## Storage comparison

[The comparison](../experiments/QATRECOMPUTEDQVNORMMEMORYCPU1.json) reuses the pinned observer while temporarily selecting the new construction classes; both original module bindings are restored. It observes the following full forward/recompute/backward peaks in both default and CPU-storage cases:

| Primitive | Length | Prior peak, bytes | Nested checkpoint peak, bytes |
| --- | --- | ---: | ---: |
| q/v LoRA | 65 | 31328 | 23648 |
| q/v LoRA | 129 | 47712 | 29792 |
| q-normalization | 65 | 24288 | 19584 |
| q-normalization | 129 | 40384 | 27776 |

All eight backward peaks improve; four no-gradient peaks remain identical. Whole outputs and other hidden arrays remain live. This is evidence for the isolated CPU implementation, without a target-length GPU fit/failure claim.

## Remaining work

No real checkpoint values, GPU model, FSDP or optimizer ran. No production updater or frozen GPU entry was edited. The eight-check `NATURAL17CHUNKEDREPLAY1` package still selects the prior factory; these new components need a separately reviewed exact-source factory/entry binding. Independent review, actual tiled CUDA forward/recompute/backward and unchanged raw natural-action parity remain required before model admission.

Then qualify real rank32 backward at 32768 with explicit CPU activation offload and measured host/D2H/GPU/collective costs. The outer 60 saved-input buffers and conditional simultaneous six-rank 65536 host envelope are unaffected. Real K6 rollout/reward/update/export/synchronization/resume/held-out quality, full controlled inference and 32768-input plus 32768-output serving remain open.
