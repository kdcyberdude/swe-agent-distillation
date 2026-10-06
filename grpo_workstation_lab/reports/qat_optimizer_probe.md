# Synthetic QAT optimizer/export/resume probe

## Status and scope

CPU implementation and four unit checks passed. **No GPU or Docker job was launched for this probe.** The entry point is `adapters/qat_optimizer_probe.py`; its output is a synthetic numerical diagnostic only. It cannot establish serving-policy parity, valid behavior probabilities, a real verifier-derived advantage, SRE learning, or the required 32,768-input plus 32,768-output fit.

The probe uses the same local QAT-effective Gemma 4 31B checkpoint, six-rank FSDP2 loader, frozen base, rank-32 alpha-64 q/v LoRA, and `resum_training.segment_loss` clipped GRPO algebra as `qat_full_update.py`. It fixes six eight-token records (two selected tokens each), rewards 0–5, and distinct fixed old log probabilities in the source. These probabilities are **invented fixture values**, not captured by an acting policy. Thus passing is an optimizer mechanics gate only; its exported adapter must never be promoted as a trained policy.

## Parent-only launch gate

The parent must first reconcile active jobs, acquire a six-GPU lease for physical GPUs 0–5, review code, and choose a fresh output path. The program independently requires `QAT_LAB_GPU_LEASE=1`, PCI bus ordering, exact visible devices `0,1,2,3,4,5`, six torchrun ranks, the exact local checkpoint path, 80 GiB host and 22.5 GiB free on each 4090 (24 GiB on each 5090) before load, and 5 GiB per-GPU free after load. It checks PCI bus and UUID, source size plus archived digest manifest, Gemma 4 softcap, rank-32 counts (30,697,345,280 frozen and 43,827,200 adapter parameters in 220 tensors), and refuses an existing output or `.partial` path. Gradient checkpointing is kept off, matching Q0B; Q0A8's separate checkpointed attention trial OOMed.

Candidate command, **not executed here**:

```bash
timeout 35m env QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_optimizer_probe.py \
  --output grpo_workstation_lab/experiments/Q0O/checkpoint
```

The program runs math SDPA, one loss/backward per rank, the same `loss * 6` compensation for FSDP rank averaging as the existing updater, global norm clipping at 1, one AdamW step at 1e-5, and a constant scheduler step. It requires empty optimizer state and scheduler epoch zero before the step, then one step and finite AdamW moments for every adapter parameter afterward. It fails on missing/nonfinite/zero aggregate q and v LoRA B gradients, any frozen parameter gradient, changed frozen base samples, or unchanged adapter digest. It atomically renames a stage directory containing PEFT adapter weights/manifest, one optimizer/scheduler/Python and Torch CPU/CUDA RNG state file per rank, and a policy version. It perturbs the live adapter, reloads exported tensors and saved state, compares adapter digest and selected log probabilities exactly, and checks optimizer moments, scheduler, RNG and frozen sentinels. Any failure leaves `.partial` for inspection; it does not overwrite or silently resume a failed run. The rename is atomic within the filesystem, without an fsync/crash-durability claim.

## Resource estimate and limits

Observed Q0B, without an optimizer, took at most 414.013 seconds and 18.615 GiB CUDA reserved per GPU for the eight-token full-model backward (`experiments/Q0B/results.json`); the 4090 maximum was 16.482 GiB. The extra AdamW state is approximately 0.35 GB total for two FP32 moments over 43,827,200 adapter parameters, typically sharded over six ranks; adapter export is about 0.18 GB of raw FP32 tensors and per-rank resume state adds disk traffic. **Planning estimate:** reserve 35 minutes, up to **20.5 GiB peak plus 2 GiB reserve on each 4090** (22.5 GiB total, under its approximately 23.5 GiB capacity), up to **22 GiB peak plus 2 GiB reserve on each 5090**, 160 GiB host RAM including reserve, and 2 GiB disk quota. These are unmeasured bounds, not a fit result. Actual free memory may be lower; the preflight rejects it. Source loading reads the 23.3 GB local checkpoint on each rank; no model copy is written.

The code checks all-rank headroom before backward, before AdamW, before export, and before reload. It rejects any phase when a rank has under 3 GiB currently free, host available memory is under 60 GiB, or prior CUDA peak reserved memory exceeds the architecture's 20.5/22 GiB limit. The post-load gate requires 5 GiB free. These checks cannot prevent a sudden peak within a kernel or collective, so the parent must retain the 35-minute process-group kill, telemetry pressure stop, and post-failure reconciliation. The Q0A8 OOM makes this an especially tentative estimate. The fixed 8-token workload says nothing about long-context memory or throughput. The Q0B cross-architecture logprob difference and Q0P2 serving mismatch remain open.

## CPU evidence

```text
benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_qat_optimizer_probe.py -v
Ran 5 tests in 0.853s — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/qat_optimizer_probe.py grpo_workstation_lab/tests/test_qat_optimizer_probe.py
exit 0
```

The tests check six distinct synthetic records, nonzero standardized advantages, the six-rank loss reduction on a small tensor, both clipped advantage signs against an independent scalar formula and derivative, the lease gate, and first-step/optimizer-resume state checks. The first CPU test run failed because the test demanded bitwise float equality and mutated an aliased optimizer state; both test checks were corrected before the passing run. Full-model step, export, and resume are **unverified until a leased run**.
