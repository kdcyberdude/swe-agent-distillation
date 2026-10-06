# NATURAL0 live identity witness, CPU qualification

**Scope.** `adapters/vllm30_v2_natural_live_witness_v1.py` is a read-only
admission and post-call attestor for the single frozen `VLLM30V2NATURAL0`
vLLM PP3 service. It does not start or stop a service, allocate a GPU, or
perform a model call. Its optional output uses an exclusive 0600 create in
the private experiment root. The parent orchestrator owns the resource lease,
server health, GPU reserve, swap, hard deadline, actor unit, and cleanup.

## Pre-request gate

The CLI takes two live snapshots of `systemctl --user show`, the exact unit
cgroup, `/proc` PID/start/command identities, `nvidia-smi` compute PIDs and
GPU UUIDs, and the owning FD of the exact `127.0.0.1:8023` LISTEN socket.
It requires the frozen NATURAL0 unit, cgroup, 32-hex-character InvocationID,
main PID, three distinct selected GPU processes in the unit, and rank/UUID
order 0→GPU-c919… / 1→GPU-5e86… / 2→GPU-1738…. It rejects a changed second
snapshot, foreign selected-GPU PID, duplicate or missing PP resident receipt,
or preexisting request/actor artifact.

For each GPU worker it requires the same live PID, process start, boot ID and
invocation in one activation, one exact source-pinned staged worker import,
and one resident receipt. It checks the pinned vLLM/lab helper bytes, the
fresh full-checkpoint SHA preflight receipt SHA and current
device/inode/size/mtime, Gemma4 model and W4A16 Marlin metadata, PP layers,
rank-32 LoRA capacity, zero loaded adapters, and three selected checkpoint
slice fingerprints per rank. The source reads only the safetensors header and
nine small slices across the three ranks. It does **not** rehash the 23-GB
checkpoint on admission and does **not** prove all resident weight bytes.

The rank→GPU mapping is a guarded launch expectation. Source inspection of
installed vLLM 0.30.0 shows multiprocess workers receive consecutive
`local_rank` values (`v1/executor/multiproc_executor.py`, lines 189–199),
and `GPUWorker.init_device` maps local rank to visible CUDA device
(`v1/worker/gpu_worker.py`, lines 372–425). The launcher pins
`CUDA_VISIBLE_DEVICES=0,1,5`; the attestor requires the actual `nvidia-smi`
UUID mapping rather than trusting that inference. Source inspection of the
staged runner shows `_dummy_run` starts from `SchedulerOutput.make_empty()`
and fills token counts, while the inserted request hook runs only while
iterating `scheduled_new_reqs` in `add_requests` (staged
`v1/worker/gpu/model_runner.py`, lines 813–819 and 1123–1130). That supports
no request receipt from this startup warmup path; the live pre gate still
fails closed if any request receipt exists.

Exact pre command after parent-owned service readiness and before actor:

```sh
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/vllm30_v2_natural_live_witness_v1.py --phase pre --output /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/VLLM30V2NATURAL0/pre_request_attestation.json
```

## Post-request join

The post phase reattests the same live service and resident bytes. It compares
the saved pre-request worker, main, listener, invocation, checkpoint and plan
identities with the new snapshot. It requires exactly three per-rank receipts
for a single native request ID, the frozen 1302-token prompt hash, zero LoRA,
and matching resident receipt SHA. It requires the terminal PID to be a live
member of the same unit with its source-pinned native output-processor import.
It checks the actor's exact frozen tokenize and one-token action bodies, live
tokenizer IDs, saved HTTP body hashes, and reruns the existing worker/native/
HTTP join including distinct native and external request IDs. The post result
includes the pre-attestation file SHA.

```sh
/home/kd/Desktop/proj/gemma_swe/benchmarks/.venv/bin/python /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/adapters/vllm30_v2_natural_live_witness_v1.py --phase post --before /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/VLLM30V2NATURAL0/pre_request_attestation.json --output /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/VLLM30V2NATURAL0/post_request_attestation.json
```

## Evidence and limits

- CPU command: `python -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_natural_live_witness_v1.py` → **10 passed**. Fixtures cover three-rank success, missing rank, stale PID, loaded LoRA drift, foreign selected-GPU PID, wrong invocation, prior request, distinct native/external IDs, missing request, LoRA request drift, and foreign terminal PID. A CPU test also checks the real local preflight/pins and nine small checkpoint slices.
- CLI import smoke: `benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural_live_witness_v1.py --help` → exit 0.
- No live NATURAL0 service or natural token was executed by this implementation agent. Final source SHA and any independent verdict are recorded by the orchestrator after review.
- The prior full-file SHA remains a hash/metadata binding to this inode, not a fresh file hash during live service. Three small resident tensors per stage and quantization structure do not prove complete resident equivalence. This one-token gate does not qualify K=6 GRPO, a rank-32 update, compaction, or the 65,536-token case.
