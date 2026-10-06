# Feed-forward and rotary chunks: CPU evidence

2026-09-30. This extends the existing tiled attention and chunked q/v/q-normalization candidate. No real checkpoint values, GPU allocation or optimizer were used. The requested rank 32, alpha 64, frozen base, K=6 objective and 32768-input plus 32768-output target remain unchanged.

## Remaining forward allocations

[Original-formula collector](../adapters/qat_remaining_activation_memory_cpu_v1.py) ran the installed `Gemma4TextMLP` and `apply_rotary_pos_emb` with synthetic BF16 CPU tensors and no autograd. Weak tensor references and deduplicated storage identities capture actual eager lifetimes at lengths 65 and 129. [Saved record](../experiments/QATREMAININGACTIVATIONMEMORYCPU1.json), SHA-256 `5bab44cd83be982ffd6dddc434be828cf913d43761173a236b1d9be65fa994cd`, pins its sources and earlier resident-base evidence.

The MLP multiply holds three BF16 intermediate-width arrays, six bytes per element. At length 65536 and actual width 21504, that scales to 7.875 GiB. Query rotary holds three BF16 query-width temporaries, another six bytes per element, alongside its BF16 input: 8 GiB at length 65536 and actual full-query width 16384. These are isolated forward allocations, unaffected by existing q/v chunks.

The optimistic phase accounting adds frozen-base shards, current input and decoder residual, then replaces the current layer's local shard with full frozen BF16 parameters. The real first full-attention layer has 1068019712 frozen BF16 bytes. At 65536 the resulting MLP/query-rotary bounds are 21.734/21.859 GiB per rank, close to the selected 4090 reserve budget of 21.988 GiB. This is an estimate of an optimistic gather increment, not measured CUDA all-gather allocation. Extra gather buffers, prefetch, adapters, other activations and backward are omitted; neither phase proves fit or failure.

## Opt-in implementation

[New factory](../adapters/qat_chunked_activations_policy_v1.py) retains the prior q/v and q-normalization chunks and adds 1024-token feed-forward and rotary chunks. Feed-forward chunks call the same original forward with aliased gate/up/down projections and activation. Rotary chunks call the unchanged installed formula on sequence views with aligned cos/sin views. Multiple outputs concatenate in sequence order; full output arrays remain.

Each attention module uses the same installed forward bytecode, defaults and closure. A copied function-local globals mapping changes only the rotary function binding. The installed module and other models retain their original rotary function. No original attention code is copied or edited. Tests check identity of every other global binding. This function-binding change is an explicit additional independent-review and CUDA/FSDP gate.

All parameter identities and state-dictionary keys, tied embedding/head, frozen base, 60 q/50 v adapters and 60 MLP modules remain intact. Existing whole-layer, attention-tile and selected-logit checkpoints remain; no new MLP/rotary checkpoint was added. The production updater and old frozen candidates are unchanged. No GPU entry for this factory is authorized.

## Functional and storage checks

[Four CPU checks](../tests/test_qat_chunked_activations_policy_v1.py) passed in 0.890 seconds:

- Real meta-model state/parameter identities and the isolated attention function binding.
- Original-versus-chunked float32/BF16 MLP output and input gradients with frozen MLP weights.
- Exact original-versus-chunked rotary output and input gradients in both dtypes.
- Actual replay scores and compacted-segment loss/adapter gradients against an unchunked synthetic Gemma at length 1027, across the 1024 boundary, with both advantage signs and nested checkpoint backward.

The attention primitive remains a CPU math shim inside the asserted efficient-only context. This is functional objective/routing evidence, not actual CUDA efficient execution or real QAT parity. The unchanged real-policy acceptance is 0.02 mean / 0.10 maximum nats. Changed MLP and q/v GEMM shapes need that gate even when CPU fixtures agree.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_chunked_activations_policy_v1 -v
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python grpo_workstation_lab/adapters/qat_chunked_activations_memory_cpu_v1.py --write
```

[Chunked storage record](../experiments/QATCHUNKEDACTIVATIONMEMORYCPU1.json) retains all operator observations. The same-sized length-65 MLP fixture falls from 24960 to 7680 transient bytes; rotary falls from 12480 to 8320. At length 129, peaks fall from 49536/24768 to 9728/16512. These observations have no autograd or CUDA workspaces.

| Length | Original MLP phase with optimistic gather | Chunked MLP | Original query rotary phase with optimistic gather | Chunked query rotary |
| --- | ---: | ---: | ---: | ---: |
| 32768 | 17.141 GiB | 13.859 GiB | 17.203 GiB | 16.203 GiB |
| 65536 | 21.734 GiB | 15.172 GiB | 21.859 GiB | 19.859 GiB |

The phase estimates use the baseline's exact per-parameter six-rank geometry. Concatenation and whole query inputs are included. Full-model forward/backward fit is still unproven: gathers/prefetch, adapters, attention, other retained activations, autograd saves, backward, optimizer, workspaces and allocator overhead remain unmeasured. This candidate creates additional forward headroom under the stated assumptions; it establishes neither universal infeasibility nor observed GPU success.

## Required next work

[Frozen CPU candidate](qat_chunked_activations_policy_v1_cpu_candidate.json) binds tests, sources, both memory records and limits. Independent exact-byte review precedes a new factory-bound GPU entry. Actual CUDA primitives, real natural-action policy parity, full-model FSDP/backward/memory and a real six-rollout update/export/sync/resume/evaluation cycle remain required. Long input/output and faithful compaction qualification remain open. Preserve all earlier failures and candidate versions.
