# NATURAL17LEARNERREPLAY4 numerical terminal repair

**CPU candidate pending a different evaluator's prelaunch review.** No GPU, Docker, systemd unit, model, task episode or optimizer was started. V1–V3 files and the frozen NATURAL17 capture remain unchanged.

This version repairs the [V3 independent block](natural17_learner_replay_independent_prelaunch_review_v3.md) in a new [adapter](../adapters/natural17_learner_replay_v4.py), [monitor](../orchestration/natural17_learner_replay_monitor_v4.py), [manifest](../experiments/NATURAL17LEARNERREPLAY4/manifest.json), [external controls](../experiments/NATURAL17LEARNERREPLAY4/external_controls_plan.json) and [tests](../tests/test_natural17_learner_replay_v4.py). The actual learner scorer and rank-32 zero-adapter setup are unchanged. The manifest still pins the 1,302 original NATURAL17 prompt IDs, 183 generated IDs, all 183 neutral raw behavior scores, local packed QAT base, six GPU UUIDs, frozen mean ≤0.02/max ≤0.10 nat per-rank screen, sampled suffix checks and `optimizer_step=false`/`qualified_for_optimizer=false`.

At terminal, V4 revalidates the ten frozen capture files and obtains their exact 183 raw serving scores. For each hash-linked rank report, it runs the pinned pure-Python `compare_scores(server_scores, learner_scores)` on the saved 183 learner scores and requires the **entire comparison record** to match, including per-action deltas, mean/max, ratios and the frozen gate result. It requires exact task/capture/contract/base/adapter identity, action-token digest, mask, rank-to-UUID mapping, math-SDPA/root-FSDP record, and no-update flags. It checks exactly the four preselected suffix summaries (`first`, `sliding_active`, `midpoint`, `last`) for the expected action indices/counts, finite nonnegative mean/max/selected deltas, threshold booleans and agreement with each rank's summary flags. Aggregate flags and status must agree with the six recomputed rank results. A coherent numerical failure raises a distinct numerical-gate error; a claimed PASS requires the same original invocation A to end with `Result=success` and exit status zero. Full per-action prefix invariance remains explicitly **unverified**; the scorer saves only four suffix aggregate screens, so this monitor does not claim more.

V4 retains V3's returned invocation/parent lease hash binding, A/B turnover rejection, create-only owner and stop-intent records, two identity checks before a named stop, 30-second missing-log handling, truncation stop, 600-second load/120-second forward no-progress checks and 900-second hard cap. These limits are configured safety controls, not measured runtime performance. The allocator caps remain 22 GiB on RTX5090 ranks and 20 GiB on RTX4090 ranks, with 2 GiB physical free reserve and zero swap. Parent must perform fresh exclusive six-GPU, host and lease admission and write the exact outer lease receipt before starting the monitor.

CPU verification, with CUDA hidden:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v4 -q
# Ran 18 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_learner_replay_v4.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY4 --dry-run
# exit 0: 1302 prompt / 183 generated / terminal 50 / no update
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_learner_replay_monitor_v4.py --dry-run
# exit 0: exact manifest SHA256
```

The new negative tests reject a passing summary with altered rank scores, a **self-consistent** failing rank comparison under a claimed passing summary, and a missing fixed suffix check. A positive fixture uses the exact frozen serving scores and computed comparison/suffix records; a coherent failing-rank fixture remains a numerical failure. Inherited tests preserve V3's failed-A terminal, A/B ownership, missing-log, truncation, source drift, exact token and no-update checks. Independently rehashed source groups match **10/10** NATURAL17 capture, **6/6** code, **9/9** model/source, and **4/4** external-control pins.

| Frozen V4 file | SHA-256 |
| --- | --- |
| `adapters/natural17_learner_replay_v4.py` | `77daa919f0b82cb5ee007c739a9a84f2b3b299cf3d0dca9fd92b9940a0fe780d` |
| `orchestration/natural17_learner_replay_monitor_v4.py` | `ece7bb1b0cfaae0a8a8d1c3c532ff5c67fe9f2135f89211f1115bd5252927a13` |
| `tests/test_natural17_learner_replay_v4.py` | `3217660fbb8907449ecd2d0762cf9e0ef1a8b3fbdc45aec5ac9d5358eae78380` |
| `experiments/NATURAL17LEARNERREPLAY4/manifest.json` | `8980cc7dd458f7811b701cdca0553faf1ceae02d7eeccc70e429d3010fae2ce9` |
| `experiments/NATURAL17LEARNERREPLAY4/external_controls_plan.json` | `d7b4d6b7b8d30379bf14c3297a6778bfec8fa55afbab223d32fd9f30da617236` |

A passing live no-update replay would establish only this one short first-action numerical screen. It would not admit a real six-attempt GRPO update, nonzero-adapter parity, compaction, or the required 32,768-input plus 32,768-output call.
