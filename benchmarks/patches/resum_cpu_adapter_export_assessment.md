# CPU-offloaded adapter export/reload candidate

The unapplied `resum_cpu_adapter_export_candidate.patch` targets trainer SHA
`d2b8d250d5d8cd1bf0336980667fa9a07498f2a10bdd654b32c60e95ba8425df`.
`adapter_state()` stages each DTensor's local shard on CUDA before calling
`full_tensor()` on the NCCL mesh, then retains the gathered LoRA matrix on
CPU. Reload and reload verification place the distributed replacement on CPU
when the target DTensor has a CPU local shard. The GPU staging scope is one
LoRA matrix at a time.

The isolated two-rank gate used physical GPUs 0,1 and the benchmark venv:

```sh
RESUM_ENABLE_GPU=1 CUDA_VISIBLE_DEVICES=0,1 timeout 20s \
  benchmarks/.venv/bin/torchrun --standalone --nproc_per_node=2 \
  benchmarks/patches/resum_cpu_adapter_export_gate.py \
  --trainer /tmp/resum_training_adapter_export_candidate.py
```

It passed in 4.7 seconds on PyTorch 2.13.0+cu130: exact safetensors readback,
exact perturbation/reload, and `verify_adapter_reload()` on both ranks. Both
ranks reported digest
`4e7da7c9d4c5b798d4d942364e225fd5503b85d9f8f4a3db23d7ba29b589c595`.
The gate uses real CPU DTensor parameters with a CUDA device mesh and NCCL,
but tiny synthetic matrices, not a real FSDP2 checkpoint or full-model run.

An earlier gate variant assigned a DTensor to `parameter.data`; that produced
invalid Python storage and made safetensors raise on `data_ptr()`. Constructing
the parameter as `nn.Parameter(DTensor)` resolved it. The trainer patch did not
need a clone or other storage workaround.
