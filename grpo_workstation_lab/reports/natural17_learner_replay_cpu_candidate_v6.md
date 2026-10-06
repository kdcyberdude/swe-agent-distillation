# NATURAL17LEARNERREPLAY6 launcher snapshot repair

**CPU candidate; independent prelaunch review pending.** No GPU, Docker, systemd unit, model, task episode, or optimizer job was launched. V1–V5 and the frozen NATURAL17 capture remain unchanged.

The [V5 independent review](natural17_learner_replay_independent_prelaunch_review_v5.md) found a producer/consumer mismatch: `lease_run.snapshot_code()` snapshots the first Python script in the command, which is the systemd exec wrapper. It writes that wrapper and the manifest to `launch.json.source_sha256`, while the V5 monitor demands an adapter key that the launcher does not produce. The V5 fixture invented the missing key, so its 25 passing tests did not cover the real launcher contract.

V6 uses a new one-shot experiment ID, output directory and service unit. Its monitor checks the **actual wrapper hash** and manifest hash from the launcher receipt. The learner adapter remains pinned by the manifest's `code_sha256`: the monitor checks those exact source files at admission and the learner validates them again before model loading. The first-action capture, six-rank no-update scorer, 0.02 mean/0.10 maximum nat gates, sampled suffix checks, original-A journal/exit proof, 900+90-second limits and resource constraints are unchanged. No V5 artifacts are reused as live receipts.

With CUDA hidden, the 26 CPU tests passed. The new integration test calls the real `lease_run.snapshot_code()` on the V6 manifest and wrapper, asserts that it produces the wrapper and manifest keys but no adapter key, and builds the launch fixture from those produced hashes. Adapter and monitor dry-runs both passed with manifest SHA-256 `36a9b811e2eb0cde6a100771933a5347dacfeb92691ed3c5bff000e28261476f`, 1,302 prompt IDs, 183 generated IDs ending in token 50, and `optimizer_step=false`.

| Frozen V6 file | SHA-256 |
| --- | --- |
| `adapters/natural17_learner_replay_v6.py` | `7cbe6e4c9123dca848a8f3f423230891f3f3421f107f781bf081ed4dd543d7a1` |
| `orchestration/natural17_learner_replay_exec_v6.py` | `eafa44cbf4965117bc8c4df471264397dbfb1f95fb196eec14e418446c72120f` |
| `orchestration/natural17_learner_replay_monitor_v6.py` | `10322c4b41bb0690e5f07a200ee24de0bc534bf43a3ed372d872eb9648e63e20` |
| `tests/test_natural17_learner_replay_v6.py` | `f69da5868b87dadd56657fae693726f02d47f2b96e19cc7b184f2a8881baa1fe` |
| `experiments/NATURAL17LEARNERREPLAY6/manifest.json` | `36a9b811e2eb0cde6a100771933a5347dacfeb92691ed3c5bff000e28261476f` |
| `experiments/NATURAL17LEARNERREPLAY6/external_controls_plan.json` | `0f1ca5ae1d00a73e22a67e86d08e8c3400970173f66d8a7d253b1205f1f0381e` |

This is only a bounded first-action parity test. A pass would not by itself establish a six-attempt task group, reward variation, optimizer update/resume, compaction, or 32,768-input plus 32,768-output qualification. Fresh independent exact-byte review and parent six-GPU admission are required before a live replay.
