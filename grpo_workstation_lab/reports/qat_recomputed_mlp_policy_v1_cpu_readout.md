# Nested MLP checkpoints: CPU candidate

## Why the additional checkpoint is needed

The [prior MLP storage witness](../experiments/QATCHUNKEDMLPBACKWARDMEMORYCPU1.json) calls the frozen chunked MLP under installed nonreentrant checkpointing. It uses synthetic BF16 CPU tensors, frozen parameters, lengths 65/129 and chunks 16/32. Forward's CPU-offload context exits before backward, matching `qat_full_update`. All eight backward cases completed finite, nonzero input gradients; four no-gradient controls also completed. The actual CPU offload pack hook ran only during forward.

Forward chunking reduced transient intermediates, but recomputation retained MLP intermediate buffers across chunks. At length 129/chunk 16, forward peaked at 9728 bytes while recomputation/backward peaked at 59424/59456 bytes. These are observed operator-visible storage lifetimes, not allocator or CUDA peaks. The earlier forward estimates do not qualify backward memory.

## Change and verification

[Candidate](../adapters/qat_recomputed_mlp_policy_v1.py) adds a nonreentrant checkpoint around each original MLP chunk when gradients are enabled and the input requires gradients. It retains the original installed MLP function, parameter objects, state keys and chunk arithmetic. No-grad calls use the original function directly. RNG preservation is disabled only for the deterministic MLP; original attention, q/v/norm/rotary chunks, LoRA rank32/alpha64 and frozen base remain selected by the prior opt-in factory.

The candidate is a new opt-in component. The frozen `NATURAL17CHUNKEDREPLAY1` worker and its source-bound GPU controls still select the prior factory. This component needs its own reviewed factory binding before real model admission.

[Three CPU checks](../tests/test_qat_recomputed_mlp_policy_v1.py) passed in 0.338 seconds:

- Actual 60-layer meta policy retains parameter identities/state keys, tied head and original MLP function. Reapplying to a changed policy rejects the unexpected type.
- Synthetic float32/BF16 primitive outputs and input gradients match the prior chunks exactly, including nested outer checkpoints and default/CPU storage contexts. No-grad outputs match exactly; frozen parameters have no gradients.
- Actual segmented loss on a synthetic two-layer float32 policy preserves exact loss and all adapter gradients for both advantage signs. Both models use layer checkpoints and CPU activation storage; base gradients remain absent and adapter gradients finite/nonzero.

The first test attempt had one fixture error: it called a nonexistent `resum_training.action_logprobs` helper. The fixture was corrected to use the existing independent full-vocabulary reference. That attempt ran 3 tests in 0.277 seconds and exited 1; the corrected run exited 0. No production source was changed by the correction.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_recomputed_mlp_policy_v1 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_chunked_mlp_backward_memory_cpu_v1.py --write
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_recomputed_mlp_memory_cpu_v1.py --write
```

The two storage commands each exited 0. The [comparison](../experiments/QATRECOMPUTEDMLPMEMORYCPU1.json) reuses the exact pinned observer while replacing only its construction class, then restores the original class binding. Both CPU/default contexts produce these results:

| Length | Chunk | Prior full forward/backward peak, bytes | Nested MLP checkpoint peak, bytes |
| --- | --- | ---: | ---: |
| 65 | 16 | 32832 | 15936 |
| 65 | 32 | 38976 | 27712 |
| 129 | 16 | 59456 | 20032 |
| 129 | 32 | 65600 | 31808 |

All eight backward comparisons improve, retain finite nonzero input gradients and leave frozen-parameter gradients absent. Four no-grad controls have identical peaks. Whole hidden/output arrays remain; at the observed candidate peak, intermediate-width buffers cover one chunk instead of all previous chunks. No target-length CUDA memory bound or full-policy fit is inferred from these tiny cases.

## Remaining qualification

No real checkpoint values, GPU model load, FSDP, optimizer or learning update ran. Independent review, actual tiled CUDA forward/recompute/backward, original natural-action policy parity and a new exact-source factory binding remain required. Then measure CPU offload, host/D2H/GPU peaks and collectives through real rank32 backward at 32768. The [60 saved layer-input finding](qat_checkpoint_storage_cpu_v1.md) still applies: this MLP change does not remove outer layer inputs or prove a six-rank 65536 CPU schedule fits. Full K6 rollout/reward/update/export/sync/resume/evaluation, controlled inference and 32768-input plus 32768-output serving remain open.
