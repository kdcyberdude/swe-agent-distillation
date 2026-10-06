# NATURAL17LEARNERREPLAY2 ownership repair candidate

**CPU-only candidate for independent prelaunch review. No GPU, Docker, systemd, model, or optimizer job was started.** The V1 replay adapter, monitor, manifest, and report remain frozen. V2 copies the exact NATURAL17 capture/replay behavior into a new experiment ID and repairs the ownership race found by the [independent V1 review](natural17_learner_replay_independent_prelaunch_review_v1.md).

The V2 monitor requires the inner `lease_run.py` `launch.json` to contain a successful exact `systemd-run` argv/source snapshot and a precisely parsed returned invocation ID **A** in stderr. It independently requires the parent-saved `lease_invocation.json` to contain the exact lease command and one matching successful lease stdout record with experiment ID, unit, six UUIDs, artifact root, 900-second cap and positive main PID. It compares A, that main PID, and the unit cgroup with the current `systemctl show` result **before** writing a create-only `monitor_ownership.json` linked to both receipt hashes and the manifest. A current same-name invocation **B** or ambiguous launch return leaves ownership unresolved and does not stop B. Every resource-triggered stop rechecks the durable owner, both receipt hashes, A/PID/cgroup and live unit identity twice before the systemd stop call. A later replacement B fails the recheck. The terminal path also requires A, zero MainPID, same/empty cgroup, prior six-worker binding, all six rank files and the saved numerical summary; summary files alone cannot certify B.

The replay itself remains exact packed-QAT Gemma4, rank-32/alpha-64 q/v zero LoRA, frozen base, math SDPA, all 183 NATURAL17 selected raw scores, 1,302 masked prompt IDs, terminal ID 50, six learner ranks and the frozen per-rank mean ≤0.02 / maximum ≤0.10 nat gate with sampled suffix checks. It performs no optimizer or policy-version step. The historical APV3 score arrays are not substituted for NATURAL17. The 900-second, 22/20-GiB allocator, ≥2-GiB physical reserve, zero-swap and five-second telemetry limits are unchanged proposed bounds, not measured V2 runtime performance.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v2 -v
Ran 12 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_learner_replay_v2.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY2 --dry-run
exit 0; 1302 prompt IDs, 183 action IDs, terminal 50, no optimizer
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_learner_replay_monitor_v2.py --dry-run
exit 0; frozen manifest SHA verified
```

New adversarial tests cover returned A/current B before binding, timed-out outer lease after A/current B, repeated stop after A is replaced by B, and terminal B with saved results. They assert no systemd stop against B. Inherited semantic capture/source/no-update tests also pass. These are mocked CPU races; an independent reviewer must verify exact source/manifest bytes and live receipt assumptions before parent admission. Parent must save the actual outer lease invocation record before launching this monitor, then freshly reconcile GPUs 0–5, host resources and competing leases. A no-update parity pass would remain only one first-action diagnostic, not a real K=6 GRPO update or long-context qualification.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/natural17_learner_replay_v2.py` | `9f50cc18f4a8671e754c83dc3b6c8623963eed79f74cdde35802fbf855c06013` |
| `orchestration/natural17_learner_replay_monitor_v2.py` | `adb44746f3e9b38052329bcb5b7b05c653cb0162d333060f008d2977b526e8f4` |
| `tests/test_natural17_learner_replay_v2.py` | `a1c19b7242ae475594f48a5b19787cd2d3cc976c40c8c8d1bb3a2417666a6052` |
| `experiments/NATURAL17LEARNERREPLAY2/manifest.json` | `12dfd5667e72feac39975d85bf2a672bb8e84bd06c3fa18ae082beda4ac87f44` |
| `experiments/NATURAL17LEARNERREPLAY2/external_controls_plan.json` | `8b9bd926f91b36321bb6798d96692b79d5838ca29ad8fed564f1cdce938729f5` |
