# Independent CPU review: NATURAL0 actor admission

**Verdict: conditional CPU PASS for the single frozen actor launch; live admission has not run.** This review used no GPU, Docker, or service process.

## Reviewed bytes and commands

- `adapters/vllm30_v2_natural_actor_admission_v1.py`: SHA256 `8254b71f603c10d8e4702582c12f4725add2bfe4993196249987ec666d9c7d62`.
- `tests/test_vllm30_v2_natural_actor_admission_v1.py`: SHA256 `04f49cc698a807e57ade2fce2e5aac194fc03f012cd2f7528a405c546e038a3b`.
- Frozen `experiments/VLLM30V2NATURAL0/actor_control_plan.json`: SHA256 `7d6e165498fb6f598fd1ec8fca0aeb0fe6a79122af93c8bc96b5ea32c58101b6`.
- `benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_natural_actor_admission_v1.py -v` → **7 passed**. `benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural_actor_admission_v1.py --help` → exit 0.
- The installed vLLM `/v1/models` code at `benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/models/serving.py` sets `ModelCard.root` to `base_model.model_path`; comparing the returned alias and resolved root to the pinned local checkpoint is compatible with that interface.
- A direct pre-service `check_actor_plan()` call failed at `ARTIFACT/imports` with `FileNotFoundError`. This is the expected current state before the V3 launcher creates its private runtime dirs; it is not a passed live admission. The post-start call must require these directories as written.

## Gate assessment

The admission binds the saved create-only 0600 pre-request witness receipt to a fresh all-PP witness while excluding only reconstructed `unit_processes[].start_time_ns`, which varies across captures. It retains PID/start ticks, service invocation, worker receipts, source hashes, resident fingerprints, and listener ownership. A five-field live snapshot mismatch was found during this review and repaired; the regression fixture now exercises the actual witness tuple. The private root, import/capture/resident dirs, actor log, exact plan SHA, pinned actor source SHA, and absence of prior actor artifacts are checked before admission.

The live gate checks active service identity and current PID starts, actor unit inactivity, exact loopback listener owned by service PIDs, `/health`, `/v1/models` alias/root, and the common 500-second latest admission point for a 360-second actor under the server's 895-second monitor cutoff. It rejects cgroup swap/OOM events, host RAM below 40 GiB, cgroup full-pressure `avg10` of at least 1.0, and selected GPU UUID/free-memory mismatch below 2 GiB. The initially missing cgroup-metric parser would have treated absent fields as zero; the reviewed source now requires OOM fields and one finite nonnegative full-pressure `avg10`, with malformed-input tests. It saves a 0600 create-only, fsynced admission receipt that includes the saved pre-receipt byte SHA and live server identity.

## Conditions before interpreting a live pass

The parent must acquire and reconcile the exact lease, keep the bounded telemetry/monitor active, run this admission only after the service is ready, then start **only** the pinned actor systemd command promptly. A changed process, resource pressure, missing endpoint, failed receipt, or elapsed time over 500 seconds closes the actor path. The final admission snapshot checks process starts and listener owners; no CPU fixture can prove the future service's resident bytes or that the actor will complete. The separate post-request witness must join the actual three PP request receipts, worker selected score, native terminal, and HTTP result before calling this one-token probe successful.

This is a short base-policy capture gate. It gives no evidence for rank-32 adapter parity, K=6 binary-reward GRPO, compaction, or the 32,768-input plus 32,768-output requirement.
