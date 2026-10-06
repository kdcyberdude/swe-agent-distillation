# FSDP2 parameter CPU offload candidate (diagnostic only)

The isolated 32,768-token six-rank probe failed in backward checkpoint replay:
4090 ranks needed a 2.00 GiB RMSNorm temporary with 1.25–1.27 GiB free;
5090 ranks needed a 1.31 GiB MLP temporary with 0.04–1.31 GiB free.
Forward saved-tensor CPU offload already used 21.003 GiB per rank. CPUOffloadPolicy
does not reduce those temporaries, but moving resident FSDP shards to CPU can
leave room for them. This is a hypothesis for a later full-six diagnostic, not
a 32k fit result.

The local checkpoint index contains 54.553 GiB of BF16 text-layer parameters
across 60 layers. Offloading the first 24 layers should move about 21.821 GiB
total, or 3.637 GiB per six-rank shard, from GPUs to host. This adds at least
21.821 GiB of persistent host memory to the existing roughly 126 GiB of
offloaded forward saved tensors; other host allocations and cgroup accounting
are additional. Full 60-layer offload would add 54.553 GiB and approach the
prior 192 GiB diagnostic cgroup ceiling, so the candidate selects 24 layers.
Per forward and backward, these layers require at least one H2D shard copy
before each all-gather, roughly 43.6 GiB total host-to-device traffic across
six ranks per step, excluding temporary buffers and any extra checkpoint replay.

`benchmarks/patches/resum_fsdp_cpu_offload_candidate.patch` is an opt-in,
diagnostic-only change to `resum_training.py`. It uses
`CPUOffloadPolicy(pin_memory=False)` for the first 24 layers, leaves the root's
tied embeddings alone, and explicitly moves local safetensors DTensor shards to
CPU after `distribute_tensor`. That explicit move is required: PyTorch 2.13's
`reset_sharded_param` pins a newly assigned shard only with `pin_memory=True`;
with pageable offload, an assigned GPU shard otherwise stays on GPU. AdamW
handles CPU and CUDA DTensor parameters in one optimizer, with state following
each local shard. The probe gradient norm now moves local CPU and CUDA sums to
CUDA before its NCCL reduction. The patch passes `git apply --check`, applies
and compiles in an isolated temporary copy, and has not been applied
to the live trainer.

GPU 4 real-checkpoint gate: PyTorch 2.13.0+cu130, BF16, rank-32/alpha-64 LoRA,
sliding layer 0 and full layer 5, 1,056 tokens, one NCCL rank, 75% GPU memory
cap, 32 GiB host reserve, pageable parameter offload. Baseline and candidates
ran in separate processes. Both all-layer and one-of-two-layer offload produced
**bitwise equal final outputs and every LoRA A/B gradient** and unchanged state
dict keys. The mixed-device NCCL gradient norm was identical in all modes
(164.815735). An AdamW step completed; all-layer optimizer states were on CPU,
while the mixed case had both CPU and CUDA states. Adapter export and reload
passed exact within-mode output restoration for all three modes. The optimizer
updates themselves produce distinct adapter digests across CPU/CUDA modes;
post-step bitwise parity was not a gate.

| Mode | GPU allocated after load | Peak allocated | Peak reserved | Host available after step |
| --- | ---: | ---: | ---: | ---: |
| No parameter offload | 4.517 GiB | 8.758 GiB | 9.822 GiB | 223.649 GiB |
| One of two layers | 3.622 GiB | 7.863 GiB | 9.820 GiB | 222.850 GiB |
| Both layers | 2.625 GiB | 6.863 GiB | 7.195 GiB | 221.853 GiB |

Host available values are point samples and fluctuate with other workloads;
the GPU allocated comparison is the meaningful one. A separate real safetensors
test loaded all 14 checkpoint state entries of Gemma text layer 0 into the
offloaded FSDP layer and asserted all sharded parameters were CPU-resident
after `assign=True`; unshard moved them to CUDA and reshard returned them to
CPU, with unchanged state keys. Logs are
`resum_fsdp_cpu_offload_{baseline,offload,mixed}.log` and
`resum_fsdp_cpu_offload_layer_load_gate.log`.

A guarded six-rank diagnostic is justified only after GPUs 0, 1, and 5 are
released and a preflight confirms cgroup headroom for the extra 22 GiB plus
at least 32 GiB reserve. Retain the isolated 15-minute timeout, synthetic
probe label, pageable activation offload, allocator trim, and per-rank peak
and host-memory logs. Abort if forward host reserve or GPU headroom drops below
the existing gates. No full-six experiment was run here.
