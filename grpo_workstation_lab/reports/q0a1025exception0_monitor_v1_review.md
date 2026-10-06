# Q0A1025EXCEPTION0 exact-unit monitor v1 independent review

**Verdict: conditional PASS for the CPU monitor implementation; GPU launch remains gated on a frozen external-control record and live admission.** This review made no GPU, Docker, HTTP, or service calls and did not edit implementation or manifests.

## Exact bytes and CPU checks

| File | SHA256 |
| --- | --- |
| `orchestration/exception0_stall_monitor_v1.py` | `1ec8fecc58805351273d48b8c27d615edd44528a3894b74777f839a0b4c2f11e` |
| `tests/test_exception0_stall_monitor_v1.py` | `a2eb4aec7c7e374304d5a4a866e98eaace0a4642e9d1d5800eea118d852eb107` |
| `orchestration/stack_monitor.py` (inherited stop/signal logic) | `5f58e300e2ec68d08a1e114376111366710bb10069a595ecda63111a08c06c8f` |
| `experiments/Q0A1025EXCEPTION0/manifest.json` | `660574088397cdbc673b1c91c19a319966f15eefede090b20902a7d8a74a9a8a` |

`/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_exception0_stall_monitor_v1.py` returned **7 passed**. `/usr/bin/python3 grpo_workstation_lab/orchestration/exception0_stall_monitor_v1.py --preflight` returned `ready: grpo-lab-q0a1025exception0.service`. `/usr/bin/python3 -m py_compile grpo_workstation_lab/orchestration/exception0_stall_monitor_v1.py` passed. The tests use fake process files and units; none exercised a live torchrun or systemd stop.

## Binding and control audit

- `assert_launch()` hardcodes the sole unit `grpo-lab-q0a1025exception0.service`, experiment root, full six-rank forward command and expected log path. Once `lease_run.py` writes `launch.json`, it requires the exact command suffix, `--unit`, `Restart=no`, `RuntimeMaxSec=900`, and `MemorySwapMax=0`. The manifest's command and unit/root must also match. The shell entry `/usr/bin/env` carries `QAT_LAB_GPU_LEASE=1`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, and `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`; the monitor checks these in the main process environment. The actual `torchrun` shebang points at the project virtual environment's Python, matching the code's `/proc/<pid>/exe` and argv layout expectation.
- Before a tick, `bind()` checks the current active unit's cgroup and main PID, its `/proc` start ticks, exact command and environment, and any prior unit receipt's command/PID. The inherited monitor binds `InvocationID` and the exact user-service cgroup; a changed invocation or PID aborts control. The stop override rechecks active state, invocation, cgroup, main PID and ticks immediately before the inherited stop's additional invocation/cgroup check. The only stop target is the hardcoded owned unit. A userspace check and `systemctl stop` are not atomic if an external actor restarts the unit between them; `Restart=no` and no manual replacement while monitored remain required.
- Rank signals use the inherited pidfd path with cgroup/start-tick recheck. One SIGUSR1 intent per rank is durably recorded after 30 seconds without that rank's trace progress; a rank is stopped after 120 seconds without its own progress, irrespective of progress on other ranks. The monitor hashes any saved named exception receipt before it stops the owned unit. Mask markers do not reset the frozen trace clock. Durable unit, identity, signal, dump, exception and stop receipts support a terminal audit. Malformed or stale artifact files could cause a conservative stop, so a fresh output location is required.
- The monitor accepts no CLI unit override and refuses arguments other than `--preflight`. It does not invoke a GPU/Docker operation itself. `--preflight` confirms the required system Python pidfd support and user-systemd availability, but does not attest a future live unit; the main loop must be launched and observed separately.

## Conditions before the parent admits the diagnostic

The current manifest still says `monitor_status: not_yet_implemented_for_this_unit` and does not pin this monitor's SHA. Freeze a versioned external-control plan or manifest revision that names the exact source/test hashes, `/usr/bin/python3` monitor invocation, 30/120-second signal/stop rules, five-second telemetry, zero swap and hard 900-second unit cap. Recheck all forward-probe source pins, fresh artifact root and exact launcher command after that revision. Only after the bridge service is terminal should the parent reconcile leases and processes, confirm current GPU/host headroom and exclusive GPUs 0–5, launch the forward diagnostic, start this monitor, and verify live `unit.json` identity and telemetry. Stop or record failure if the monitor does not bind promptly. The source checks are not a successful 1,025-token forward and grant no backward, optimizer or context qualification.
