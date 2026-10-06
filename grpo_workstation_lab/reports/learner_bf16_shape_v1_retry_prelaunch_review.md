# LEARNERBF16SHAPEV1 attempt-2 independent CPU prelaunch review

**Verdict: PASS for one bounded retry after fresh resource admission.** The telemetry setup defect that ended attempt 1 has a source-pinned, CPU-tested repair. No retry has run at review time. This PASS does not qualify a BF16 numerical result, the learner/actor parity gate, a GRPO update, or the 65,536-token target. I launched no GPU, Docker or service unit and edited no implementation file.

## Attempt-1 evidence and preservation

The [failure report](learner_bf16_shape_v1_attempt1_failure.md) identifies `KeyError: 'gpu_uuids'` at the original `sample_resource.py:71`: telemetry read the controlled manifest, while this diagnostic stores the UUID list and exact timeout in `launch_manifest.json`. The archived `telemetry_unit.log` has that traceback. The archived exact-unit monitor `stop.json` and `stopped.json` bind invocation `5227750dad3c41b6b187108d0ae6d428` and reason `telemetry_heartbeat_missing`; the six workers reached only `before_load` receipts in `unit.log`. There is no `after_load`, score, rank or result receipt. This is an infrastructure failure before a model forward.

I independently read [artifact_inventory.json](../experiments/LEARNERBF16SHAPEV1/attempts/attempt_01_telemetry_failure/artifact_inventory.json), SHA256 `77fd59d6bc6b8b754a0c64d2668cdb9147691b4acf558d2e011d0194baf0de0d`: all **21** listed files are present, no extra or missing preserved file exists, and every saved SHA256 recomputes exactly. The archive includes the original telemetry source at SHA256 `30f199abc957a528659ff3cfd9a90ee83462771c38c7a12742870a320611fd37`, the prior control plan, launch/lease receipts, logs and bound stop receipts. At the active experiment root, `rg --files` lists only `manifest.json`, `launch_manifest.json`, and the revised `external_controls_plan.json`; no old launch, code snapshot, heartbeat, telemetry, phase or monitor receipt can be mistaken for attempt 2.

`/usr/bin/python3 grpo_workstation_lab/orchestration/reconcile.py` returned `active: []`. A read-only `systemctl --user show` for the GPU, monitor and telemetry unit names showed each `LoadState=not-found`, `ActiveState=inactive`, and `MainPID=0` after the parent reset only the owned failed transient units. This supports exact-name reuse without stopping an unrelated unit; it is a snapshot and must be rechecked immediately before admission.

## Repair and exact current controls

| Artifact | SHA256 |
| --- | --- |
| revised `orchestration/sample_resource.py` | `c69d7f13119f56cfdbd98ddab874e0edb041c99b33df9ee7a233982a267e2a39` |
| new `tests/test_sample_resource_launch_manifest_v1.py` | `6e7b7c9814bba843d51d82ed7a30c96f7f99b4ad9ab2edbd6392ef2adcc99e5f` |
| retry `experiments/LEARNERBF16SHAPEV1/external_controls_plan.json` | `76ee899de119636b56aed1199f1e810a4e89f149937e9d41338a8233f5309763` |
| controlled manifest | `0eefc365b2d0b82f4daa057e9582d5d528cee4fd1ab5260bfc15ebf97e75e585` |
| launch manifest | `9f58030c76052b92974ae9910799d00526c4aaa17cda9cf33416f511f7deeb19` |
| exact-unit monitor | `90f915f74df6b97658d2f7d9124aeb0276daf357f21e62f95e292d2d6463f300` |

`telemetry_request(folder, controlled_manifest)` preserves the original direct-field behavior when controlled `resource_request` has both `gpu_uuids` and `timeout_seconds`. For this new split-manifest form it requires matching experiment ID and controlled-manifest byte hash, exact artifact root and physical-GPU indices, agreement with any controlled UUID/timeout field that is present, a launch timeout no greater than the controlled maximum, and one distinct UUID per physical index. On the actual frozen BF16 manifests, a CPU-only call returned exactly six planned UUIDs and `1200` seconds. It never substitutes guessed GPU identities. The new test exercises legacy behavior without a launch manifest, a bound-launch fake telemetry loop through one heartbeat, and ID/hash/root/index/timeout/duplicate-UUID rejection.

From repository root, `timeout 60s /home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_sample_resource_launch_manifest_v1.py grpo_workstation_lab/tests/test_learner_bf16_shape_v1.py grpo_workstation_lab/tests/test_learner_bf16_shape_v1_monitor.py` returned **39 passed in 1.23 s**. `/usr/bin/python3 grpo_workstation_lab/orchestration/learner_bf16_shape_v1_monitor.py --preflight` returned `ready: grpo-lab-learnerbf16shapev1.service`. The revised plan pins the new telemetry source and test hashes plus the unchanged controlled/launch manifests, adapter/monitor/lease sources and exact commands. The preflight revalidated these current bytes. I did not run actual GPU telemetry sampling; the unchanged `sample()` path and real device readings still require the retry's heartbeat/telemetry receipts.

## One-retry admission and stop rule

The parent should freshly reconcile leases, selected-GPU compute PIDs, the three exact unit names, host RAM/disk and GPU UUID/free-memory reserves; GPU6 remains excluded. Use the same frozen 1,200-second six-GPU launch command with `MemorySwapMax=0` and the revised telemetry/control plan. Launch telemetry immediately after the GPU lease, confirm it is active and writes a fresh `heartbeat.json` and `telemetry.jsonl` row resolving all six UUIDs, then launch the monitor and save a new `external_controls_launch.json` within its 20-second startup grace. The monitor must bind only the new GPU InvocationID, main PID/start ticks, six workers and new receipts. If telemetry fails to heartbeat again or any other setup fault occurs, preserve the second attempt's exact files and unit results, reconcile the lease, and **do not automatically launch attempt 3**. Diagnose and independently review a new proposal before spending more GPU time.

The repaired telemetry path does not weaken the monitor's fail-closed stop or its terminal result criteria. The prior [full prelaunch review](learner_bf16_shape_v1_full_prelaunch_review.md) still describes its 600-second load, 120-second per-forward, zero-swap/2-GiB free-reserve and complete-score gates. As before, the parent must reconcile selected GPU processes and exact unit results after termination before promoting any numerical result.
