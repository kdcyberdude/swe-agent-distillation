# NATURAL15 independent CPU prelaunch review

**Verdict: PASS for one bounded natural-token diagnostic, conditional on fresh parent resource admission.** This is a source and fault-test review, not a live capture or a GRPO qualification. I did not launch a GPU, Docker environment, service, actor, or lease.

The frozen proposal is `grpo_workstation_lab/experiments/VLLM30V2NATURAL15/proposal.json`, SHA-256 `1ad62e9df3c90b64753f95d6ab251128da00bdd64e4b62829a763022cce4cc68`. I independently rehashed all 17 `source_sha256` entries: **17/17 match**. The external controls' manifest, contract, monitor, terminal gate, parent helper, and live-gates SHA-256 bindings also match current bytes. Monitor SHA-256 is `97c1dabf0bd5d5e007ac80282987c0f5879b95ce1da1063f30b9cc5abf925c01`; terminal gate is `3ddf49cc7acb1606cbbc63bc17a79db64721333f43a739fe0609c6ccd63825fe`; test file is `988fa8463b239df7d486c1a796020db2b13f1297761e8a01a15aa86e937a2f56`. The resident launcher dry-run rechecked its installed/staged small-file pins and the saved full-weight-hash preflight's current device/inode/size/mtime without rereading 23 GB of weights.

The versioned monitor's `verify_actor_launch()` now accepts the NATURAL14-observed actor state only with the saved `systemd-run` invocation, actor launch/start receipts, matching admission hash and server identity, completed one-token neutral-density join, `ActiveState=inactive`, `Result=success`, `MainPID=0`, empty exact actor cgroup, and original PID absent or reused with different start ticks. It also permits `ActiveState=not-found` with no systemd result, but still requires the joined token and the same PID/cgroup clearance; that path establishes token completion without proving the process exit code. It rejects a changed invocation, a reported failure result, surviving original PID, and occupied cgroup. Its exact actor stop checks invocation/PID/start/cgroup again just before the stop command. Ambiguous launches still leave an unresolved marker. The terminal gate refuses an unresolved actor and requires the joined token plus matching all-PP post witness when the stop reason says `all_pp_post_attestation_complete`. The post witness source itself requires three PP request and native-finish receipts, unchanged selected base/quantization samples, pinned worker/native/HTTP join, and matching live tokenizer IDs. A configured 65,536 model length does not qualify the 32,768+32,768 case.

The selected service remains the exact local `models/gemma-4-31b-it-qat-w4a16-ct` QAT checkpoint on physical RTX5090 GPUs 0/1/5, PP3, port 8023, strict V2 capture tap, `--no-async-scheduling`, neutral one-token sampling, no loaded adapter with rank-32 serving capacity. It reserves 8 CPU threads, 32 GiB host RAM, 2 GiB free VRAM headroom per selected GPU, no Docker slot, 900 seconds active plus 90 seconds stop plus 10 seconds reconciliation, at most 3,000 reserved RTX5090 GPU-seconds. A real learned rank-32 adapter is not present in this probe.

Independent commands, run with `CUDA_VISIBLE_DEVICES=''`:

```text
benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural15_parent_launch_v1 -q
# Ran 28 tests in 4.517s; OK
benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural15_resident_launcher_v1.py --dry-run
# exit 0; exact local model, PP3, GPU0/1/5, rank32 capacity, 65536 configured, strict source pins
/usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural15_parent_launch_v1.py --dry-run
# exit 0; cpu_preflight_only; lease receipt before monitor/telemetry support
```

**Launch condition:** parent re-runs shared lease/process, selected GPU UUID/free-memory, host RAM/swap, disk, port, and unrelated-job admission immediately before `--execute`, then records terminal unit/cgroup/TMP/lease reconciliation. A passing one-token capture is only a serving/parity dependency. Real task episodes, K=6 binary-reward groups, update/resume/evaluation, compaction, nonzero-adapter parity, and target combined context remain unverified.
