# APV3OUTLIERTRACE3 CPU launch-receipt repair

Status: CPU prepared for independent prelaunch review. No GPU, Docker, HTTP, model load or unit was launched. TRACE2 source and failed experiment evidence remain intact.

## Observed TRACE2 failure

`orchestration/lease_run.py` itself wrote `experiments/APV3OUTLIERTRACE2/launch.json` with the exact resolved GPU `systemd-run` argv, return code and code-snapshot hashes. The parent's outer launch script then overwrote that file with its own `lease_run.py` CLI argv. The TRACE2 monitor correctly required the resolved GPU command and exited before monitoring. Parent stopped the unit before model load. TRACE3 changes the receipt layout, not the exact GPU launch gate.

## TRACE3 receipt contract

The frozen `experiments/APV3OUTLIERTRACE3/external_controls_plan.json` keeps the exact GPU lease CLI, resolved GPU systemd argv, monitor/telemetry systemd argv, unit names, 1800-second caps, logs, source hashes and 5-second telemetry. The parent must let `lease_run.py` write `launch.json` and **leave that file untouched**. The parent records its separate CLI argv, return code and stdout in a new `lease_invocation.json`, before starting telemetry and monitor. Both receipts must exist before the monitor starts.

`orchestration/apv3_outlier_trace3_monitor.py` checks the resolved GPU launch argv exactly against the frozen plan, requires return code zero and code-snapshot hashes for the frozen manifest and adapter, then checks the separate outer CLI receipt against the exact lease command. It parses the lease stdout JSON and binds the experiment ID, unit, six UUIDs, artifact root, timeout and launch PID. On each tick it verifies that live systemd MainPID equals the lease PID, plus the existing invocation, cgroup, PID start ticks, executable, command and environment checks. It refuses to stop a replacement unit.

TRACE2's seven-GPU parser, 720-second bounded model-load window with one 600-second stack signal, 30/120-second forward stall controls, partial-final-JSONL handling, first rank exception receipt, physical-free and zero-swap gates, and original frozen #5 FIRST 1302+183 IDs/indices/head/QAT/math settings carry forward unchanged. This remains a no-update diagnostic; prior APV3FIRSTREPLAY0 numerical parity failure remains failed.

## CPU checks

- `/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_apv3_outlier_trace_v4.py` — 9 passed, including the real `assert_launch()` path against simulated `lease_run` and separate parent receipt bytes, exact command rejection and live PID binding.
- `/usr/bin/python3 grpo_workstation_lab/orchestration/apv3_outlier_trace3_monitor.py --preflight` — `ready: grpo-lab-apv3outliertrace3.service`.
- `/usr/bin/python3 -m py_compile grpo_workstation_lab/adapters/apv3_outlier_trace_v4.py grpo_workstation_lab/orchestration/apv3_outlier_trace3_monitor.py` — passed.

Independent reviewer should check exact bytes and the parent receipt-writing command before GPU admission. No TRACE3 launch receipts or diagnostic results exist yet.
