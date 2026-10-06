# Tiled learner binding and remaining LoRA memory constraint

CPU work on 2026-09-30; no real checkpoint tensors, GPU allocation or optimizer were used.

## Actual policy and loss entry

[Thin factory](../adapters/qat_tiled_policy_v1.py) constructs the existing rank-32/alpha-64 policy on meta using `resum_training.make_policy`, then explicitly selects the registered tiled attention backend. It preserves the original q/v wrapper class, frozen base and tied head/embedding. The existing production updater and all frozen GPU candidates remain unchanged.

[Three CPU checks](../tests/test_qat_tiled_policy_v1.py) passed in 0.657 seconds; [result and source hashes](qat_tiled_policy_v1_cpu_candidate.json), SHA-256 `090e4af84f9b629610a28fc93a28c25be02507b483a4680762ca0b11cc4f4215`, retain both earlier failed fixture runs and corrections. The real local configuration produces 60 q adapters, 50 v adapters, 43,827,200 trainable LoRA parameters and 30,697,345,280 frozen base parameters. Its ten full-attention layers use K=V and have no v projection; `num_kv_shared_layers=0`. All real-model parameters remain meta tensors.

The synthetic two-layer float32 CPU Gemma exercises the unchanged `replay_v3_first.score` and `qat_full_update.episode_segment_loss` functions at length1027, with action positions5,19,1023,1024,1026 and a1024-token window/tile. A math primitive substitutes for the unavailable CPU efficient kernel while asserting the candidate's efficient-only context. A separate full-vocabulary reference checks next-token alignment, softcap/log-normalization, both advantage signs, clipping and the original `6 × episode_action_count` denominator. Prompt/copied tokens contribute neither scores nor action count. All adapter gradients agree within the recorded tolerances, are finite with nonzero learning signal, and frozen base gradients remain absent. Nested layer/tile/logit checkpoint recomputation completes.

This checks routing, masks, objective and gradient integration. It does not qualify the real BF16 QAT values, CUDA efficient kernel, FSDP collectives, full-model memory or natural-policy parity. Those require separately reviewed real GPU entries and retain the existing0.02-mean/0.10-max-nat policy criteria.

## Eager full-sequence LoRA remains too large at65536 under current residency

[Storage collector](../adapters/qat_lora_projection_memory_cpu_v1.py) ran on CPU with CUDA uninitialized and saved [QATLORAPROJECTIONMEMORYCPU1](../experiments/QATLORAPROJECTIONMEMORYCPU1.json), SHA-256 `e56ac9044123b12187e94a20335051f21e9dbf540c7a31fe81ca354af31164ba`. It instantiates the actual factory's nested `LoRALinear` class with synthetic small CPU weights, BF16 base/input and FP32 adapters. Weak tensor references and storage deduplication observe its eager no-grad operator lifetimes without retaining dead intermediates.

At the final addition, one FP32 delta and three BF16 tensors are simultaneously live: base projection output, converted delta and addition output. The65×32 fixture records20800 transient bytes, exactly `65 × 32 × (4+2+2+2)`. This isolates a forward allocation independent of attention. The real full-attention q projection maps5376 input features to16384 output features.

The conditional resource bound adds that same eager layout to BF16 projection input and optimistic resident frozen-base shards. It uses the installed `Shard(0)._local_shard_size_and_offset` for each parameter and preserves the loader's replicated tied embedding. Per-tensor padding, LoRA shards, all-gathers, prefetch, other activations, attention, backward, workspaces and allocator overhead are excluded.

| Sequence | Full q LoRA intermediates | Projection input | Optimistic base per4090 rank | Sum |
| --- | ---: | ---: | ---: | ---: |
| 32768 | 5.000 GiB | 0.328 GiB | 11.718 GiB | 17.046 GiB |
| 65536 | 10.000 GiB | 0.656 GiB | 11.718 GiB | 22.374 GiB |

Each selected4090 has24564 MiB, leaving21.988 GiB after the required2 GiB reserve. Thus the unchanged eager, untiled LoRA path at65536 exceeds this budget on ranks2/3/4 under the stated BF16/FP32, resident-base and six-rank assumptions. Attention tiling alone cannot qualify that configuration. The32768 bound establishes neither fit nor failure because substantial costs are omitted.

This is a CPU storage observation plus a source/geometry-based bound, not a measured CUDA OOM or a hardware-wide impossibility result. Projection tiling, offload, fusion or changed distribution may alter it and need separate qualification.

## Next required work

The already frozen GEMMATILEDKERNEL1 primitive remains a valid small candidate for dimension512/sliding CUDA forward/backward qualification after independent review and fresh admission. A new full-model replay entry must explicitly bind the tiled factory, exact source/lease controls and natural-policy acceptance before allocation. A65536 full-model candidate also needs a qualified way to bound LoRA projection intermediates; do not extend this unchanged eager projection path to that length on4090s. Real K=6 collection/update/export/sync/resume, target input/output serving, compaction and held-out evaluation remain open.
