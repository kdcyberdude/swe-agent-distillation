# Unapplied first60 32k train-step candidate

The candidate patch is based on `benchmarks/resum_training.py` SHA256
`0c062a7035ad27db725971bbcbf6b4d4d4da8ef3d81abf47b1d6131362b3363a`.
Patch SHA256: `c683e6f3ae36667f444c60a572a1d7ee07b5df52bc618a627300d987f38e5d08`.
The live trainer is unchanged. This is review-only and must remain unapplied
until a complete six-rank synthetic 32k optimizer step passes on the same model,
helper, PyTorch build, GPU layout, and 224 GiB cgroup cap. CPU checks alone do
not open that gate. The existing 32k first60 artifact is a configuration and
manifest; its specified output log is absent, so it is not completion evidence.

The opt-in train-step bundle is `--fsdp-cpu-offload-first-layers 60
--chunked-lora-delta --unpinned-cpu-offload --trim-cache-before-backward`.
It requires rank 32, alpha 64, 1024-token FP32 LoRA delta chunks, 128-token
logit chunks, Flex attention, a maximum of 32768 tokens per segment, and the
32 GiB system and 1 GiB GPU reserve settings. The default train-step path
remains available. The candidate uses pageable activation saves and FSDP
parameter shards for all 60 text layers; it stages resumed optimizer state on
CPU.

Each rank votes on **separate** cgroup, system, and GPU margins before every
segment forward. The forward thresholds are finite cgroup headroom >=144 GiB,
system `MemAvailable` >=160 GiB, and current GPU headroom >=1 GiB after an
allocator trim. The first60 sizing observation supplied for review is about
154 GiB cgroup and 163 GiB system before forward under a 224 GiB cap. After
forward and trim, every rank votes before backward on cgroup >=16 GiB, system
>=32 GiB, and current GPU headroom >=1 GiB. The expected first60 values are
about 27/39 GiB. A post-backward vote uses the same smaller thresholds. These
are admission checks, not a guarantee against an OOM inside either phase.

The patch adds a collective finite-loss vote before backward and computes the
LoRA norm with mixed CPU/CUDA gradients by moving each local squared-gradient
scalar to the CUDA reduction device. Successful guarded updates record the
trainer, chunk-helper, and candidate-patch SHA256s, exact memory configuration,
and per-rank segment margins and peaks in `training_state.json`; each rank also
emits `train_segment_memory`. It preserves the existing loss, logprob parity,
world-size scaling, adapter export, and checkpoint identity gates.

Real training can contain many unequal-length segments per rank. Their
activation lifetimes, cumulative gradients, allocator fragmentation, and
optimizer state can differ materially from a single equal-length synthetic
probe. The pre-update logprob audit runs before the per-segment guards.
The guards cannot recover from an OOM during forward or backward, and no
full multisegment update or mixed-device resume has been run. The synthetic
optimizer step is the next validation gate; real rollout validation remains
separate after that.

`test_resum_train_step_32k_guard_candidate.py` copies the exact source into a
temporary directory, applies and compiles the patch, checks the CLI and bundle,
and simulates collective cgroup/system/GPU failures, missing finite cgroup,
trimmed GPU headroom, and a peer nonfinite loss on CPU. It passed, as did
`git apply --check`. No GPU was run for this candidate.
