# QAT attention qualification proposal

**Status: Q0A8 GPU attempt failed before its first completed pass.** The adapter is
[`adapters/qat_attention_probe.py`](../adapters/qat_attention_probe.py); CPU tests are
[`tests/test_qat_attention_probe.py`](../tests/test_qat_attention_probe.py).
No SDPA/Flex parity, long-context capability, or efficiency claim follows from
the current evidence.

## Q0A8 failure and one-variable diagnostic

**Observation:** `experiments/Q0A8/unit.log` records CUDA allocation failures
on all six ranks at 16:43:18–16:43:21 UTC. Its `telemetry.jsonl` reaches
31,450 MiB on GPU 0, 24,041 MiB on GPU 2, and 32,011 MiB on GPU 5. No
`qat_attention_pass` was emitted, so neither backend completed a measured
forward/backward. The OOM is a failed attempt and must not be overwritten.

**Comparison:** `STATUS.md` records Q0B's successful eight-token math-SDPA
backward with peak reserved memory 16.482 GiB (4090) and 18.615 GiB (5090).
Q0B did not enable gradient checkpointing. Q0A8 enabled non-reentrant
gradient checkpointing after load in `qat_attention_probe.py`. Other
differences, including explicit masks and forward hooks, remain; the current
evidence does not establish which difference caused the OOM.

**Next diagnostic:** `--no-gradient-checkpointing` skips only that enable call.
The default remains checkpointed. Use it with `--mode small` under a *new*
parent-approved ID and lease to test whether this one change removes the
eight-token OOM. Keep the same mask, backend order, selected-token loss,
gradient audit, and 1,800-second cap. The pass and failure JSON now state
`gradient_checkpointing` explicitly. An uncheckpointed pass would support
the next investigation; it would not establish checkpointing as the sole
cause, nor justify the 1,025-token or 2,048-token stage.

## Controlled comparison

The script uses the same `resum_training.make_policy` SDPA/Flex paths and
`FLEX_KERNEL_OPTIONS` as the existing runner. It loads the local packed QAT
checkpoint through `init_qat_fsdp2_policy`, which dequantizes the frozen base to
BF16 and creates FP32 rank-32, alpha-64 q/v LoRA. Six ranks are required.
`qat_load_probe.require_lease`, `verify_rank_gpu`, and `source_digest` enforce
the assigned PCI/UUID mapping, exact checkpoint path, and recorded source
digest/size. The digest check reads the precomputed inventory manifest; it is
not a fresh 23 GB hash. No optimizer is constructed or stepped.

Each mode makes **one** serial SDPA math reference and Flex candidate pass on
the same loaded weights. An explicit all-ones 2D input mask enters the Gemma 4
text model; hooks validate the 60 delivered per-layer masks and require the
1,024-token sliding mask at longer lengths. The model is in train mode with
non-reentrant gradient checkpointing by default. Loss is the mean negative softcapped
log probability of the last two tokens. Each backend records synchronized
forward/backward seconds, peak allocated/reserved CUDA memory, free GPU/host
memory, selected output parity, sampled **local-shard** q/v LoRA B gradient
parity, and the all-parameter Q0B gradient audit. Output parity uses the
runner's relative-L2 <= 0.05 and cosine >= 0.995 gates. `max_abs` is diagnostic.
Per-rank JSON records retain the 5090/4090 distinction through GPU UUID.

## Stage gate and bounded command template

The parent must register a fresh manifest and reconcile all GPU leases/jobs,
including Q0P2 and Q0H, before any launch. Use the same six UUIDs and PCI
indices as `experiments/Q0H/manifest.json`, a 1,800-second manifest timeout,
and an external 1,800-second kill timeout. The per-rank internal deadline also
rejects elapsed time >= 1,800 seconds at pass boundaries; an in-kernel stall
requires the external timeout. One mode per lease; never run the modes together.

```sh
# Template for a parent-issued, reconciled GPU lease only; do not run ad hoc.
QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  timeout --signal=TERM --kill-after=30s 1800s \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_attention_probe.py --mode small --max-seconds 1800 \
  --no-gradient-checkpointing
```

1. `small` (8 tokens): Q0A8's default checkpointed attempt failed with OOM.
   For the proposed one-variable retry, use the diagnostic flag above. Require
   all six ranks and SDPA/Flex forward, backward,
   finite q/v gradients, and parity before scheduling the boundary mode.
2. `boundary` (1,025 tokens): replace `small` with `boundary` in a fresh lease.
   Review 5090 and 4090 memory/time separately. Any OOM, timeout, missing
   sliding mask, nonfinite value, or parity failure stops promotion.
3. `long` (2,048 tokens): only after boundary review, use `--mode long
   --allow-long` in another fresh lease. This full-model reference may be too
   expensive on a 24 GiB 4090 or within 30 minutes. If so, record the failure
   and design a smaller controlled comparison; do not infer 65,536-token
   capacity from a Flex-only pass.

This is a synthetic selected-token attention/gradient test. It does not test
rollout provenance, the frozen evaluation partition in
`configs/evaluation_contract.json`, GRPO, optimizer update, serving parity,
resume, or the 32,768-input plus 32,768-output goal.

## CPU review result

`benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_qat_attention_probe -v`
passed 4 tests on 2026-09-28. They cover the diagnostic checkpointing switch,
long-stage opt-in and deadline, topology and backend-mask failures, and
boundary positions. GPU retry evidence is pending. Existing observations:
`STATUS.md` records Q0B's six-rank eight-token
math-SDPA backward pass and cross-architecture output discrepancy; `Q0H` was
registered to localize that discrepancy. Neither qualifies this comparison.
