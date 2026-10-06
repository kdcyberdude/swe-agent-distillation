# Chunked replay binding: CPU evidence

2026-09-30. [Binding component](../adapters/qat_chunked_replay_binding_v1.py) selects the chunked activation factory before the existing six-rank replay reaches its FSDP weight loader. This is a CPU-tested component; a complete GPU worker, manifest, launcher and monitor have not been supplied or approved.

## Actual worker construction

[Four checks](../tests/test_qat_chunked_replay_binding_v1.py) passed at 20:25 UTC in 0.322 seconds:

- The actual `natural17_learner_replay_v6.run()` calls the original replay worker and policy constructor through the new binding. A deliberate cutoff at `init_qat_fsdp2_policy` captures the real 60-layer meta policy before any checkpoint tensor read.
- A wrong-rank construction rejects and restores the original constructor after an exception.
- Four scoring receipts preserve the exact NATURAL17 full and prefix input IDs, action positions and returned vectors, with truthful factory/backend metadata.
- Changed inputs, missing efficient dispatch, math fallback, nonfinite scores, an extra scoring call and a mismatched worker start time reject without a receipt.

The first check uses actual frozen capture/source validation and the real original meta-model constructor. CUDA device operations, NCCL/distributed operations, device identity and memory gates are mocked. The full checkpoint hash lookup is also mocked, avoiding a 23-GB binary read. The loader cutoff means no real checkpoint values, FSDP execution or forward ran. Constructor and replay globals are restored by the test.

The scoring checks deliberately fabricate efficient profiler events and score vectors on a real meta policy. They test input/order/receipt filters, not actual kernels or numerical policy parity. CUDA remained uninitialized, and no optimizer or GPU job was created.

```sh
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_chunked_replay_binding_v1 -v
```

## Binding and receipt contract

The process-local constructor binding permits one original rank-32, alpha-64, SDPA construction of the specified base. Before loading, it selects `gemma_tiled_efficient_training_v1` and applies the existing 1024-token q/v, q-normalization, MLP and rotary chunks. Facts check 60 q, 50 v, 60 q-normalization and 60 MLP wrappers, tied head/embedding, and the unchanged installed attention bytecode with its isolated rotary binding. The constructor restores on exit.

The scorer accepts only the original four calls in order: all 183 action scores, then prefixes with 1, 2 and 92 action scores. Receipts bind rank, physical GPU UUID, current systemd invocation, manifest digest, worker PID/start ticks, exact input digest, action positions, score vector/digest and observed operator counts. Real execution would require at least `60 * ceil(sequence_length / 1024)` efficient forward dispatcher events per call, with no math, Flash or cuDNN fallback. The BF16 reduction permission must remain unchanged. Receipt creation uses the existing create-only atomic writer.

The old rank report's hardcoded `math_sdpa` field remains unchanged and is explicitly marked nonauthoritative in companion receipts. This component does not yet connect those receipts to a new terminal evaluator or independently reviewed worker. The existing 0.02 mean / 0.10 maximum nat gate, full 183-token action and suffix checks remain required; no tolerance was changed.

## Remaining execution work

[Frozen CPU record](qat_chunked_replay_binding_v1_cpu_candidate.json) pins this component, tests, imported sources, installed Transformers sources and the original capture/contract. Independent exact-byte review and a complete new worker/manifest/launcher/monitor package precede GPU admission. Actual CUDA primitive forward/backward, real QAT natural-action scores, six-rank FSDP memory/backward, real K=6 reward/update/export/sync/resume/evaluation and 32768-input plus 32768-output qualification remain open. Earlier candidate versions and failures are preserved.
