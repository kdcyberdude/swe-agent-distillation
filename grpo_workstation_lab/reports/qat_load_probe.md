# Six-rank QAT-effective-weight load diagnostic

## Status and scope

Implemented 2026-09-28 in `adapters/qat_load_probe.py`. **No GPU load has
been launched by this work.** The probe only constructs the text policy and
calls `qat_train.init_qat_fsdp2_policy` with the existing
`resum_training.make_policy(rank=32, alpha=64)`. It does not run a forward,
backward, optimizer step, rollout, or log-probability parity check. A passing
load is a prerequisite for those gates, not evidence that GRPO works.

The CLI requires `QAT_LAB_GPU_LEASE=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, exact
`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, six torchrun ranks, the canonical local
checkpoint path, at least 80 GiB host MemAvailable (also bounded by cgroup
headroom), and at least 18 GiB free per GPU. It uses a 20-minute process-group
timeout and stage-level rank error exchange. A rank failure inside an FSDP
collective may still force peers to wait for that timeout. The external
`timeout` below provides a 25-minute wall-time limit.

Before model construction or weight loading, each rank obtains its actual PCI
bus ID from `cudaDeviceGetPCIBusId` and its UUID from NVML. Both must match
the pinned physical GPU inventory for that rank: buses `01,02,21,C1,C2,E1`.
GPU 6 on bus `E2` is explicitly excluded. This guard addresses the first Q0L
attempt: without `CUDA_DEVICE_ORDER=PCI_BUS_ID`, CUDA local rank 5 resolved to
physical GPU 6. The parent stopped Q0L before model load.

A lightweight, single-process check (no weights) of `verify_rank_gpu(5)` with
the corrected two CUDA environment variables returned
`{'cuda_local_rank': 5, 'pci_bus_id': '00000000:E1:00.0',
'uuid': 'GPU-1738707b-dfa6-96df-839a-a291d4272011'}` in 0.48 seconds,
exit 0. This also confirms that `libcudart.so.13` and `pynvml` resolve in
`benchmarks/.venv`.

## Conditional command for the parent lease holder

From repository root, after reconciling current GPU jobs and lease state:

```bash
timeout 25m env QAT_LAB_GPU_LEASE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 \
  benchmarks/.venv/bin/torchrun --standalone --nproc-per-node=6 --max-restarts=0 \
  grpo_workstation_lab/adapters/qat_load_probe.py \
  2>&1 | tee grpo_workstation_lab/experiments/qat_load_probe.log
```

The parent should capture the pipeline exit status (`set -o pipefail` in
shells where needed) and retain all six JSON `status=pass` lines. Each rank
reports elapsed time, CUDA allocated/reserved peaks, CUDA free memory before
and after, host available memory before and after, process peak RSS, global
text-model base/LoRA counts, 410 packed plus 423 plain source mappings,
verified rank PCI bus ID/UUID, embedding/head tie, and three source-versus-loaded BF16 SHA256 fingerprints.
The representative weights are early q, late q, and early layer norm.

`inventory/model_safetensors.sha256` supplies the full-file source digest
`1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`.
The probe checks the manifest format and expected 23,265,352,448-byte source
size, then reports the digest as **manifest asserted, unverified in this run**.
The file was previously hashed by inventory; this diagnostic intentionally
avoids six simultaneous full-file hashes. Selected effective weights are
independently read and hashed on every rank for direct source-to-loaded
comparison. This samples values; it cannot prove every tensor value.

## Planning estimate

The static model plan in `reports/qat_impl.md` gives 30,697,345,280 frozen
text parameters, 61.39 GB BF16 if dense, and 43,827,200 FP32 LoRA parameters
(175.3 MB) before gradients. Ideal six-way base sharding averages 10.23 GB
per GPU, plus replicated tied embedding/head, temporary all-gathers, adapter
weights, CUDA context, and allocator overhead. The source file is 23.27 GB.
Based on that size and six concurrent reads/decompressions, reserve **up to
25 minutes** for this bounded diagnostic; actual elapsed time and peak memory
are unmeasured until the parent runs it. The 18 GiB GPU floor is an admission
guard, not a proven fit guarantee; CUDA OOM remains possible.

## CPU verification

```text
benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_qat_load_probe.py -v
Ran 3 tests — OK
benchmarks/.venv/bin/python -m py_compile grpo_workstation_lab/adapters/qat_load_probe.py grpo_workstation_lab/tests/test_qat_load_probe.py
exit 0
```

The CPU tests cover the lease/device-order/world-size/path admission, pinned
rank identities including GPU 6 rejection, and the pinned manifest. They do
not exercise CUDA, FSDP collectives, dequantization, or
post-load fingerprints.
