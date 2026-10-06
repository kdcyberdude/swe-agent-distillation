# QATSERVICEV3 parent support independent prelaunch review

**Decision: BLOCKED for live launch.** V3 closes the V2 false-success stop receipt in its covered CPU cases, but its launch path can claim and stop a different invocation after a timeout or unit turnover. This review launched no GPU, Docker, model, systemd unit, or request, and did not edit the candidate.

## Frozen material and checks

- Helper `orchestration/qatservicev3_parent_support.py` SHA256 `db9c362a6c9f4c54db3c2d38423f22723e636de6d700c662aa824bcfc0d3747e`.
- Plan `configs/qatservicev3_parent_support_plan.json` SHA256 `ddf33360d9a93d99144404b0ea47fd049540fd9beebf32d7d1bb015b4cb2a07b`; all **10/10** referenced source hashes match. The frozen QATSERVICEV2 manifest hash matches `d349728c5d031db6fce34ed54323126b4f09e0e19ac012a44d417cb6806bb256`.
- Test `tests/test_qatservicev3_parent_support.py` SHA256 `152bf29fd79d971074d02450955ef3278073537bf85b9e9c2a5a626f08bee9fb`.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 -m unittest grpo_workstation_lab.tests.test_qatservicev3_parent_support -q`: 8 tests passed. The helper's `--dry-run` returned `manifest_sha256_matches=true` and the exact telemetry/promotion support-unit names. Dry run checks only the manifest hash; full pinned-source preflight is on `--execute`.

V3's `stop()` now enumerates attempted units, refuses any attempt without an owned receipt, checks an unresolved marker, and requires exact terminal proofs before writing `parent_support_stop_v3.json`. Repeated `stop()` rechecks current terminal state and rejects invocation turnover. That addresses the specific V2 stop-path counterexample. The service/support plan still reserves RTX5090 GPUs 0/1/5 and port 8023 for 7,200 seconds plus 90 seconds stop, with zero swap and no Docker slot. Telemetry and promotion are separate capped units outside the shared service lease; parent must budget their CPU/RAM and prove post-stop port/GPU/TMP/lease clearance separately.

## Blocking launch counterexample

`launch_one()` writes an attempt, calls `systemd-run` or `lease_run.py`, then calls `identity(ops, unit, allowed_cmdlines)` **without checking the invocation returned by the launch command**. `identity()` proves only that the *current* unit has the expected name, command, PID and a plausible cgroup. If invocation A exits and the same-named unit is started again as B with the same command before this snapshot, V3 saves B as its owner. For a successful command, a CPU injection with launch stderr `invocation ID: aaaa...` and current unit invocation `bbbb...` returned an owner receipt for B. The saved launch result was never bound to that receipt.

The timeout branch can affect another job directly. I injected `TimeoutExpired` after a launch attempt, with a current same-named, same-command unit at invocation B representing a later start. `launch_one()` saved B as owned, called `systemctl --user stop` on B, and raised `QAT launch returned an error after exact unit creation`. It wrote **no** unresolved marker. No real systemd operation occurred in this reproduction. The existing timeout test models only a still-live original invocation; it does not distinguish this turnover. Source: `qatservicev3_parent_support.py` `identity()` and `launch_one()` around lines 95–164. An allowed command and unit name alone do not prove that the current invocation is the one started by the attempted launch.

## Required versioned repair

For a successful `systemd-run`, save and compare its returned invocation ID with the current unit before writing an owner receipt or stopping it. Bind service launch to `lease_run.py`'s saved launch receipt/invocation and lease identity as well. After a timeout with no trustworthy returned invocation, leave the attempt unresolved and do not stop a newly observed same-command unit solely by name/cmdline; require independent exact-invocation evidence or parent reconciliation. Add negative CPU cases for success-returned A/current B and timeout-after-A/current B, alongside the existing exact-A timeout and repeated-stop cases. Then repin and independently review the new version. The V2 evaluation service cannot supply GRPO behavior probabilities regardless of this support repair.
