# Two-rank real-checkpoint FSDP2 CPU parameter offload gate

**PASS** on 2026-09-28. Two NCCL ranks used physical RTX 4090 GPUs 2 and 3, one GPU per rank. GPUs 0, 1, and 5 remained with the QAT episode; GPU 4 was untouched. This is a 1,056-token, two-layer slice (checkpoint layers 0 sliding and 5 full), not a full-model or 32k result.

The isolated [gate](resum_fsdp_cpu_offload_two_rank_gate.py) built Gemma on meta, applied FSDP2 to each layer, then assigned rank-local safetensors DTensors. It used BF16 base weights, rank-32/alpha-64 q/v LoRA, a 75% per-process GPU allocation cap, pageable `CPUOffloadPolicy(pin_memory=False)` for layer 0 in the mixed run, and a 300-second command timeout per run. Baseline and mixed were separate two-rank processes. The candidate trainer patch was not modified by this gate. Root embeddings and final norm in this slice were replicated; the validation targets the layer-local load and offload path.

Both ranks had **bitwise identical output and all six local LoRA A/B gradients** between baseline and mixed runs (all max absolute differences zero). The all-reduced gradient norm was 195.154022 on both ranks and modes. AdamW stepped successfully with CPU and CUDA state in the mixed run. All 17 local layer-0 parameter shards were on CPU immediately after safetensors `assign=True`; unshard moved them to CUDA and reshard returned them to CPU. Layer 5 shards stayed on each rank's CUDA device.

| Per-rank metric | Baseline | Mixed | Difference |
| --- | ---: | ---: | ---: |
| GPU allocated after load | 3.571 GiB | 3.124 GiB | -0.447 GiB |
| GPU peak allocated | 6.717 GiB | 6.269 GiB | -0.448 GiB |
| GPU peak reserved | 8.365 GiB | 8.385 GiB | +0.020 GiB |
| Process peak resident host memory, rank 0 / 1 | 5.514 / 5.515 GiB | 5.961 / 5.965 GiB | +0.447 / +0.450 GiB |
| Host MemAvailable after step, rank 0 / 1 | 221.573 / 221.584 GiB | 220.751 / 220.751 GiB | point samples |

The process RSS increase closely matches the GPU allocated decrease. `MemAvailable` is a system-wide point sample and includes concurrent workloads; it should not be interpreted as this process's allocation.

Artifacts: [baseline log](resum_fsdp_cpu_offload_two_rank_artifacts/baseline.log), [mixed log](resum_fsdp_cpu_offload_two_rank_artifacts/mixed.log), and baseline rank-local reference tensors in the same directory. The logs include per-rank manifests, every parameter placement, parity results, memory, and optimizer state placement. SHA-256: gate `85fbd937f257dd67ae80161a1d058f65e1414bcc724ea539c7d879b0028e530a`; candidate patch `b6034a279f061cbf57823a6ba617b5109a430695844a754ba6e2432405748321`; baseline log `00eabe8b9cf4c34f8a31b32ec9f2cc8bfe9a51c4ea44d5d90b721721f5419b27`; mixed log `79839d82d70793b62db6a0de776e0d98905f5aa2fa2586b0880fee0273b7aba3`.
