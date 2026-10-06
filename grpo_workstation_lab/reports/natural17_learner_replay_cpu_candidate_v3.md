# NATURAL17LEARNERREPLAY3 terminal and log watchdog repair

**CPU-only candidate for independent review. No GPU, Docker, systemd, model, or optimizer job was launched.** V1/V2 files remain frozen. This version addresses the [V2 independent prelaunch blockers](natural17_learner_replay_independent_prelaunch_review_v2.md) while preserving the exact NATURAL17 capture, packed QAT base, six-rank rank-32 zero-adapter replay, frozen 0.02 mean/0.10 maximum nat gate, suffix checks and no-update semantics.

The monitor retains V2's returned systemd invocation A, parent lease stdout/MainPID and hash-linked ownership receipt. At terminal it now requires the current unit to be exact A with zero MainPID and unchanged/empty cgroup; a declared passing replay additionally requires `ActiveState=inactive`, `Result=success`, and `ExecMainStatus=0`. It rehashes all six rank reports, checks their manifest links, 183 finite learner scores and no-update flags, and checks the summary's manifest, NATURAL17 join and frozen contract hashes and six pass flags. A failed A unit with prewritten passing files is classified as failure and cannot return success. A saved `failed_numerical_gate` is reported as a numerical failure, separate from an identity/infrastructure failure.

The log watcher now treats a missing or unreadable `unit.log` as a transient state. If it remains absent for 30 monotonic seconds while the exact-owned unit is active, it issues the normal hash-linked exact-owned stop intent and stop. A size decrease is treated as truncation and stopped immediately. A file disappearing between stat and read is caught as a missing state. This retains the 600-second load, 120-second forward, and 900-second hard bounds, selected GPU worker/cgroup binding, physical free and host pressure gates. No same-name replacement unit B is adopted or stopped by the monitor's tested paths.

CPU evidence:

```text
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_natural17_learner_replay_v3 -q
Ran 14 tests — OK
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/natural17_learner_replay_v3.py --output-dir /home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY3 --dry-run
exit 0; 1302 prompt IDs, 183 generated IDs, terminal ID 50, no optimizer
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/natural17_learner_replay_monitor_v3.py --dry-run
exit 0; frozen manifest hash verified
```

Adversarial CPU tests include failed same-invocation A with prewritten passing files, allowed successful A with linked rank files, a missing log through its bounded stop path, log truncation, returned A/current B, timeout after A/current B, repeated stop after replacement and terminal B. Mocked tests do not establish live scheduler timing or memory headroom. Parent must obtain independent exact-byte review, save the outer lease receipt before monitor startup, freshly reconcile all six GPU UUIDs and other resources, and review terminal receipts before any promotion. A passing short no-update replay would not authorize K=6 GRPO, compaction or the combined 65,536-token call.

Frozen SHA256:

| File | SHA256 |
|---|---|
| `adapters/natural17_learner_replay_v3.py` | `56e08beeb71ed30ca8a3a78589a3d8ec6f509ebfc006e454952d332ef4fe5eb1` |
| `orchestration/natural17_learner_replay_monitor_v3.py` | `d9ab09141ac457c2c3abcf983f1b5c4ab809913a78476794427968ea7347720f` |
| `tests/test_natural17_learner_replay_v3.py` | `a63080f15e7445b81a2cf35d0105267d2b38c3808b34722af503ebb74da388d2` |
| `experiments/NATURAL17LEARNERREPLAY3/manifest.json` | `6e9378b960461bb3a66c7fb882e2c58aef8f2a53f2bb4468e0d2865be98d948c` |
| `experiments/NATURAL17LEARNERREPLAY3/external_controls_plan.json` | `83dc67ee2d3ed80000aeb2df791d079b9754e770b9f22a3e16951fa1fff9bc5b` |
