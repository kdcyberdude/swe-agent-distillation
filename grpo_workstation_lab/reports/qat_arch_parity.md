# QAT six-rank architecture forward diagnostic

## Status and reason

Implemented CPU-side on 2026-09-28 in `adapters/qat_arch_parity.py`. **No GPU, Docker, serving, or optimizer execution was performed for this probe.** Q0B observed the same eight-token input give selected log probabilities `[-12.110898, -6.564723]` on all three 5090 ranks and `[-12.225147, -6.625630]` on all three 4090 ranks (`experiments/Q0B/results.json`, `reports/q0b_review.md`). The maximum two-token gap is 0.114249 nat. Q0B's dense head reference agrees within each rank, so a forward trace is needed to locate the first cross-architecture divergence.

## Probe contract

- Reuses `qat_train.init_qat_fsdp2_policy` and `resum_training.make_policy` with the exact local packed-QAT checkpoint, dequantized BF16 effective frozen base, q/v LoRA rank 32 and alpha 64. It uses Q0B's token IDs, positions 5 and 7, training mode, PyTorch math SDPA, and Gemma 4 final logit softcap 30. It asserts all LoRA B weights are zero during the forward. There is no backward, optimizer, adapter export, or model update.
- Reuses `qat_load_probe.require_lease`, `verify_rank_gpu`, `source_digest`, and headroom checks. It requires `QAT_LAB_GPU_LEASE=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, visible physical GPUs `0,1,2,3,4,5`, exactly six NCCL ranks, ≥80 GiB available host memory, ≥18 GiB free per GPU before load, and ≥5 GiB free per GPU after load. The source digest is a manifest-and-size assertion, **not a fresh full-file hash**. A 20-minute process-group timeout and parent command timeout bound hangs.
- Forward hooks capture both selected hidden-state vectors (the states predicting positions 5 and 7) at embedding, attention output, MLP output, decoder-layer output for each of 60 layers, and final norm: 182 stages. Each rank retains about 3.7 MiB of BF16 traces; one six-rank gather adds about 22 MiB. Stage names and order are checked. The result records rank-local exact hashes, RMS/max magnitudes, and all 15 rank-pair per-stage maximum absolute, RMS, and left-relative RMS differences. It identifies the first nonzero and first `>0.001` absolute-difference stage. The 0.001 screen is a fixed localization aid, **not an acceptance tolerance**. The full machine-readable JSON is written exclusively to a parent-supplied new file; stdout prints its SHA256 receipt.
- During the assembled forward, hooks hash two 16×16 tiles from frozen q/v projection weights at layer 0, q at layer 59, and v at layer 58. The model has 110 q/v LoRA modules; some late layers have no v projection, including layer 59. The tied embedding/head is checked by object identity and a hash of the eight input-token rows. This detects sampled weight mismatch across ranks; it does not prove all loaded weights equal. The output also records two raw selected logits, two full-vocabulary softcapped selected log probabilities, GPU capability, matmul flags, peak memory, process RSS, free memory, and elapsed time per rank. Sentinel mismatch gives a failed result and nonzero exit.

## Proposed new experiment manifest and resource request

Parent should register a **new** diagnostic ID and precreate its artifact directory after reconciling existing processes, leases, and GPU 6's unrelated job. Suggested manifest fields:

```json
{
  "parent": "Q0B",
  "stage": "A",
  "hypothesis": "The first rank-pair activation difference localizes to a specific Gemma4 forward stage under the unchanged math-SDPA eight-token path",
  "controlled_change": "Forward-only activation/weight-sentinel capture on the same six-rank QAT FSDP loader and token IDs",
  "model_path": "/home/kd/Desktop/proj/gemma_swe/models/gemma-4-31b-it-qat-w4a16-ct",
  "source_sha256_from_prior_manifest": "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20",
  "rank": 32,
  "alpha": 64,
  "sequence_tokens": 8,
  "selected_positions": [5, 7],
  "base_frozen": true,
  "optimizer_step": false,
  "resource_request": {
    "physical_gpu_indices": [0, 1, 2, 3, 4, 5],
    "per_gpu_peak_vram_gib_estimate": 21,
    "per_gpu_reserve_gib": 2,
    "host_ram_peak_gib_estimate": 120,
    "host_ram_reserve_gib": 40,
    "disk_output_quota_gib": 2,
    "docker_slots": 0,
    "ports": [],
    "timeout_seconds": 1500
  },
  "success_gate": "Six guarded ranks, complete 182-stage traces, finite output, zero LoRA B, matching sampled frozen weights and tied head, pair metrics saved; numerical differences are findings, not automatic failure",
  "provenance": "Eight-token forward diagnostic only; no policy-parity or optimizer admission"
}
```

The 21 GiB per-GPU, 120 GiB host, and 25-minute bounds are **planning estimates**. Q0B measured a maximum 18.615 GiB CUDA reservation and 20.605 GiB process RSS for a forward/backward in roughly 414 seconds (`experiments/Q0B/results.json`). The new hooks/gather have not been measured on GPUs. Monitor cgroup swap/pressure, host memory, per-UUID VRAM, unit status, and output integrity as in Q0B. Do not overwrite Q0B artifacts.

Parent-only conditional command from the repository root, after assigning a new experiment ID and lease:

```bash
set -o pipefail
timeout 25m env QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_arch_parity.py \
  --output grpo_workstation_lab/experiments/<new-id>/arch_parity.json \
  2>&1 | tee grpo_workstation_lab/experiments/<new-id>/unit.log
```

Save `arch_parity.json`, the rank-0 SHA256 receipt, process-group/unit terminal exit, telemetry and SHA256s. Interpret `pairs[].first_nonzero_stage` and per-stage metrics by same-5090, same-4090 and cross-architecture groups. An embedding or sampled-weight mismatch points toward state/load; an attention-only rise points toward attention/projection arithmetic; a gradual rise requires a controlled follow-up setting change. These are diagnostic interpretations, not established causes. The eight-token math path cannot qualify 1,024-token sliding behavior, efficient attention, serving parity, a GRPO update, or the 32,768-input plus 32,768-output requirement.

## CPU verification

```text
benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_qat_arch_parity.py -v
Ran 5 tests in 2.462s — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/qat_arch_parity.py grpo_workstation_lab/tests/test_qat_arch_parity.py
exit 0
```

The tests cover the checkpoint's 110-module projection layout, stage order and selected-state indexing, pair classification and first-difference localization, sentinel sensitivity, and lease/order rejection. They construct the model on meta; they do not load checkpoint tensors or exercise NCCL/GPU hooks.
