# NATURAL7 independent prelaunch review

Reviewed 2026-09-29, CPU-only. **Verdict: FAIL; do not launch NATURAL7.** The new helper fixes NATURAL6's missing outer-receipt ordering on its normal path, but a post-lease failure before support setup can leave the GPU service running without an owned cleanup attempt. The support command plan is also mutable without an exact-byte pin at parent preflight. A versioned repair and fresh review are required before a GPU lease.

## Scope and exact bytes

I read the project and lab instructions, the NATURAL6 independent terminal report and incident receipts, NATURAL7 manifest, external controls, actor/live gate plans, parent helper, monitor, and shared lease launcher. The exact local QAT model, rank-32 serving capacity, PP3 on physical RTX 5090 indices 0/1/5, port 8023, one archived task-#5 token, and configured 65,536 context are **planned**, not newly measured here. The manifest declares 900 seconds active plus 90 seconds stop plus a 10-second reconciliation margin: **1,000 estimated reserved wall seconds / 3,000 RTX 5090 GPU-seconds**, with zero swap and no Docker slot. NATURAL6's live monitor failed before any actor call because `lease_invocation.json` had not been written when support launched.

| Reviewed artifact | SHA256 |
| --- | --- |
| `orchestration/vllm30_v2_natural7_parent_launch_v1.py` | `302e90a96718fac55706c70a25e89b2ad3a89e9aa86a3341fca9d15da0a8ef2b` |
| `experiments/VLLM30V2NATURAL7/manifest.json` | `f84a359b0b998c3a5daf25390ca70ea9b26ec59cec69c7d4ced591a9ba28192c` |
| `experiments/VLLM30V2NATURAL7/external_controls_plan.json` | `cfc10e841f03989615b183be8afbd867d0ab77ba0f3180a9673f78dfeefd0a4b` |
| `orchestration/vllm30_v2_natural7_monitor_v1.py` | `fca5a48dd2c246540ae5e28a60bd388230df78395716ab3d0324bb816644bdd0` |
| `adapters/vllm30_v2_natural7_resident_launcher_v1.py` | `4cef70cc4bee22c9541f62eefa8016b5f9bdae63ae2f4d16c34737470286d519` |
| `orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `tests/test_vllm30_v2_natural7_parent_launch_v1.py` | `ff8bcd0e184b89afe9e0700f1321ba409c122c0c561f8dea98ebd1bb69233a42` |

The submitted 10/10 NATURAL7 parent tests passed independently with `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural7_parent_launch_v1 -q`. The `/usr/bin/python3 .../vllm30_v2_natural7_parent_launch_v1.py --dry-run` passed and printed the resolved shared lease command and monitor-then-telemetry order. No NATURAL7 `lease_invocation.json` exists. These tests exercise the normal order and an in-`try` telemetry launch failure; they do not cover the blocking earlier failure window.

## Blocking findings

1. **GPU service may survive a rejected lease receipt.** `launch_sequence()` calls `lease_run.py`, writes `lease_invocation.json`, then opens and validates `launch.json`, parses lease stdout, checks service identity, and writes the initial `parent_support_launch.json` **before** entering its `try` block. Its cleanup of owned monitor/telemetry/GPU units exists only inside that later block. Any exception after `lease_run.py` starts the service but before the block—receipt-write failure, missing or mismatched launch JSON, malformed outer stdout, unit identity race, or initial support-state write failure—exits without an exact GPU stop or durable support-failure state. In an independent CPU fake-ops fault injection, a successful fake lease followed by a mismatched `launch.json` raised `shared lease launcher receipt differs`, left the fake GPU unit active, wrote `lease_invocation.json`, wrote no support-state receipt, and issued **zero** `systemctl stop` calls. The persistent shared lease may still detect the live unit, but that is recovery work, not the claimed failure cleanup.
2. **Support commands are not frozen by parent preflight.** `preflight()` checks the manifest hash and parent/lease source hashes but does not compare `external_controls_plan.json` to a fixed digest, or require exact monitor/telemetry command bytes. It merely checks that those entries are lists. Later `launch_sequence()` checks each command's first three tokens (`systemd-run`, `--user`, exact `--unit=...`) and executes the rest unchanged. In a private temporary fixture I changed `monitor_command` to `systemd-run --user --unit=grpo-lab-vllm30v2natural7-monitor.service /bin/true`, updated the self-consistent manifest hash, and `preflight()` accepted it. The monitor itself cannot protect a run in which the expected monitor command was replaced. The independent report SHA for controls is useful to a human reviewer but not enforced by the helper at execution.

## Required repair and re-review

Place every operation after calling the shared lease launcher within a fail-safe ownership/reconciliation path, including the outer receipt write and launch identity validation. If a live unit cannot be safely tied to the exact invocation/PID/cgroup, record the unresolved live lease and stop before support; do not stop a possibly unrelated unit. Freeze the controls file and complete support command bytes (or reconstruct commands from pinned source/constants) before the shared lease call. Add CPU fault tests for the pre-support failure windows and command tampering, then prepare a fresh versioned manifest/helper with new hashes. Parent must still perform a fresh live resource admission; a normal-path dry-run cannot authorize this candidate.

No GPU, Docker, service, or lease was launched or modified by this review.
