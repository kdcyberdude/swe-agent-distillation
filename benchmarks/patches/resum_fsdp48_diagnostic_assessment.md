# Unapplied 48-layer FSDP2 CPU-offload diagnostic

The six-rank first-24-layer 32,768-token diagnostic completed forward on every
rank, then 4090 ranks 2–4 failed in MLP SiLU backward on a 1.31 GiB allocation
with about 0.28 GiB free. After forward cache trim, each 4090 had about
11.27–11.29 GiB reserved. This is evidence that additional resident shard
relief is worth testing; it is not evidence that 48 layers will complete 32k.
Source: `benchmarks/results/resum/training_probe/full32k_fsdp24_chunked_unpinned_trim_v1.log`.

The checkpoint index contains 54.553 GiB of text-layer BF16 weights. Its first
24 layers contain 21.821 GiB; the first 48 contain 43.643 GiB. Going from 24
to 48 should move another 21.821 GiB to host, or 3.637 GiB of rank-local
shards off each GPU. This adds PCIe transfer time and may create temporary
overlap during checkpoint replay.

At the observed 24-layer run, system `MemAvailable` after forward was about
70.27 GiB at the lowest 4090 rank. A simple extra-shard projection for 48
layers is 48.45 GiB, leaving about 16.45 GiB above the existing 32 GiB system
reserve. The reported cgroup peak was 168.61 billion bytes. Adding 21.821 GiB
of shards projects a 192 GiB `MemoryMax` margin of only 13.15 GiB, below the
new 16 GiB cgroup gate. With a bounded **208 GiB** cap, the projected margin
is 29.15 GiB. These are estimates; actual runtime allocation may differ.
Use `MemorySwapMax=0` and do not loosen a failed preflight without new evidence.

`resum_fsdp48_diagnostic_candidate.patch` is unapplied. It permits diagnostic
`--fsdp-cpu-offload-first-layers {0,24,48}` and leaves train-step unchanged.
For a 48-layer 32k run, after model load a six-rank MIN vote requires a finite
cgroup memory limit with at least **144 GiB** headroom (128 GiB activation
allowance plus 16 GiB slack) and system `MemAvailable` at least
`min_host_available_gib + 128`. For the 8k warm-up, those extra allowances are
48 GiB cgroup and 32 GiB system. Immediately before backward, another
six-rank MIN vote requires **16 GiB cgroup headroom**, the configured system
reserve (at least 32 GiB), and 1 GiB trimmed GPU headroom. Any rank's failing
vote aborts all ranks before backward. Existing pageable saved-tensor and GPU
headroom diagnostics remain intact.

The only numerical change is which already-sharded text layers use the same
`CPUOffloadPolicy(pin_memory=False)` and post-safetensors CPU DTensor placement.
Earlier one- and two-layer real-checkpoint gates showed bitwise output and LoRA
gradient parity for offloaded versus non-offloaded layers. There is no new
48-layer or full-model parity measurement here because this task prohibited
GPU work. Run the guarded six-rank 8k diagnostic before attempting 32k.

`test_resum_fsdp48_diagnostic_candidate.py` applies the patch in a temporary
copy, compiles it, checks the CLI and cutoff logic, and exercises cgroup,
system-host, GPU, unlimited-cgroup, and peer-rank failure decisions on CPU.
`git apply --check` and the CPU test pass. The live trainer and prepared
production train-step patch remain unchanged.
