# Chunked q/v projection and q normalization: CPU candidate

Recorded 2026-09-30. No real checkpoint values, CUDA allocation or optimizer were used. This is an unqualified implementation candidate for the requested rank-32 QAT training path.

## What changed

[Opt-in factory](../adapters/qat_chunked_qv_policy_v1.py) extends the existing tiled-attention factory with 1024-token chunks for q/v LoRA projection and q normalization. Each chunk calls the original installed forward function on a sequence view. Multiple outputs are concatenated in the original sequence dimension. The wrappers alias the original parameters: state-dictionary keys, parameter identities, frozen base, tied embedding/head, rank 32 and alpha 64 are preserved. The real meta configuration has 60 q adapters, 50 v adapters and 60 q-normalization modules. Full-attention K=V layers have no v projection.

The existing outer Gemma layer, attention-tile and selected-logit checkpoints remain in use. There is no new projection checkpoint. The production updater, old frozen factories, GPU packages and historical records were not edited. A new GPU entry must explicitly select and bind this candidate before use.

## Functional evidence

[Four CPU checks](../tests/test_qat_chunked_qv_policy_v1.py) passed in 0.756 seconds:

1. Real meta-model parameter identities, state keys, adapter topology and tied head remain intact.
2. Synthetic original-versus-chunked LoRA output, input gradients and adapter gradients agree within the recorded float32/BF16 tolerances.
3. Original-versus-chunked q normalization outputs and BF16 input gradients match exactly; float32 gradients agree within eight dtype epsilons.
4. The actual replay-score and compacted-segment loss entries agree with an unchunked synthetic Gemma reference at length 1027 across the 1024 boundary. Both advantage signs, clipping, action masks, original episode denominator and nested checkpoint backward are covered. Adapter gradients are finite with a nonzero learning signal; frozen base gradients are absent.

Command:

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_chunked_qv_policy_v1 -v
```

[Frozen result and source pins](qat_chunked_qv_policy_v1_cpu_candidate.json), SHA-256 `2fb6a82eff816e049935a7edb592a1cc1d10a806e4096712cd76ac6de22b3e5f`, record all fixture tolerances and the earlier failed CPU attempt. Its zero-tolerance float32 normalization-gradient assertion differed in six of 2080 values, with maximum absolute difference 2.384185791015625e-7; only that CPU fixture tolerance was corrected. The real-policy acceptance remains 0.02 mean / 0.10 maximum nats.

The attention primitive is a CPU math shim inside the asserted efficient-only candidate context. These tests do not demonstrate actual CUDA efficient dispatch, real QAT arithmetic, FSDP reduction, model-policy parity or full-model backward.

## Memory evidence and limits

[CPU collector](../adapters/qat_chunked_qv_memory_cpu_v2.py) ran with CUDA uninitialized and saved [QATCHUNKEDQVMEMORYCPU2](../experiments/QATCHUNKEDQVMEMORYCPU2.json), SHA-256 `880fbb94789221fa8fcbf7cbec2fb93da8489ac99bce7553ac0c04b3911fd87a`. It uses weak tensor references and deduplicated storage identities to observe eager no-autograd lifetimes of the actual original classes and new wrappers with synthetic CPU weights.

| Isolated fixture | Original peak | Chunked peak |
| --- | ---: | ---: |
| BF16 input/base, FP32 LoRA, length 65, output 32, chunk 16 | 20800 bytes | 8320 bytes |
| Installed q norm, BF16 [1,65,4,8], chunk 16 | 18720 bytes | 8320 bytes |

The initial [v1 memory record](../experiments/QATCHUNKEDQVMEMORYCPU1.json) remains preserved. Its raw observations were correct, but its scaled original-q-normalization estimate counted one FP32 statistic tensor instead of the two observed at peak. V2 corrects that estimate; chunked concatenation peaks and candidate phase bounds are unchanged.

The following estimates use the real full q output width 16384, chunk 1024, BF16 activations, FP32 adapters and the previously captured optimistic six-rank frozen-base residency. The two phases are considered separately. Concatenation retains chunk outputs and allocates the full output; it is not constant-memory streaming.

| Sequence | Projection transient | Projection phase bound | Q-norm transient | Q-norm input | Q-norm phase bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32768 | 2 GiB | 14.046 GiB | 2 GiB | 1 GiB | 15.046 GiB |
| 65536 | 4 GiB | 16.374 GiB | 4 GiB | 2 GiB | 18.374 GiB |

Phase bounds include the optimistic 11.718 GiB frozen base and 0.328/0.656 GiB hidden input on ranks 0–4; rank 5 is slightly smaller. The selected 4090 capacity after the required 2 GiB reserve is 21.988 GiB. These bounds no longer exclude this candidate by the isolated q/v forward allocations. They do not prove fit: adapters, all-gathers, prefetch, other activations, RoPE, MLP, attention, saved tensors, backward, workspaces and allocator overhead remain unmeasured. Autograd may retain additional per-chunk data. No CUDA peak or OOM was observed.

## Required next evidence

Independent exact-byte review precedes any new GPU entry. Then qualify actual projection/normalization/attention forward and backward on both GPU types with numerical and operator receipts. Chunking changes GEMM shapes, so exact real QAT natural-action replay must meet the unchanged policy gate. Full-model FSDP memory and backward, a genuine K=6 update, export/synchronization, checkpoint/resume and held-out evaluation remain required. The 32768-input plus 32768-output boundary and faithful compaction are still unqualified. This CPU candidate advances that path without establishing a hardware-wide limit or a completed reproduction.
