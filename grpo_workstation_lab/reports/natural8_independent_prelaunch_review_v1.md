# NATURAL8 independent prelaunch review

Reviewed 2026-09-29, CPU only. **Decision: FAIL; do not launch the frozen NATURAL8 package.** The helper repairs NATURAL7's pre-support failure window and pins the full support command arrays, but a support `systemd-run` call can create a unit and then fail before returning an invocation ID. That unit is omitted from both exact cleanup and the unresolved-support record. A versioned repair and another exact-byte review are required.

## Exact reviewed bytes

| Artifact under `grpo_workstation_lab/` | SHA-256 |
| --- | --- |
| `orchestration/vllm30_v2_natural8_parent_launch_v1.py` | `41812f97d4e26e77b714de4c2c4773b7f74095240b19661b124eed580565eecc` |
| `experiments/VLLM30V2NATURAL8/manifest.json` | `e993e405a24779d42b22d7d916aac88810becf9aa8aecd9d30f13b15c75ab7b1` |
| `experiments/VLLM30V2NATURAL8/external_controls_plan.json` | `72f5bfe62083119be0b1cc118513e9c4a5fb887fad35e2d8993099ddaef720a6` |
| `experiments/VLLM30V2NATURAL8/actor_control_plan.json` | `f7e05b442439013980ff07a45df72cba02e80584d49d595e1d1989dffa4223f1` |
| `experiments/VLLM30V2NATURAL8/live_gates_plan.json` | `f42d4718c2a09441527a5a8a549796bb0eca628a43b3f7addba995470354f0a3` |
| `orchestration/vllm30_v2_natural8_monitor_v1.py` | `334a4efb234704253d2586e6c73fcdc69ae37227e15bb6bb43a09fcf35545c6a` |
| `tests/test_vllm30_v2_natural8_parent_launch_v1.py` | `eea751453b746b85ecaa4da7705b8473d7e56ba325d411667373409a0f96492b` |
| [CPU candidate report](natural8_postlease_cleanup_cpu_candidate_v1.md) | `cf3cd2c72693484566498eb91b5d10d06e25d8fea6881d9388b089e7edcca257` |

The package's [NATURAL7 independent rejection](natural7_independent_prelaunch_review_v1.md) identified cleanup gaps after the shared lease and mutable support commands. NATURAL8 `preflight()` now requires its own source SHA, shared `lease_run.py` SHA, approved manifest SHA, a canonical digest over all controls, and separate canonical SHA digests of both support argv arrays. The self-source SHA field is normalized to `<self>` only for the full-controls digest; the actual helper SHA is checked separately. A changed monitor command fails preflight in the supplied test. The resident launcher checks its pinned model/source list and previously full-hashed 23-GB weight file identity, size, mtime and inode; this is a preflight attestation, not a new full weight rehash by this reviewer. The monitor checks the live gate, actor/admission, launcher, plan, and command sources before promotion. Parent must still recheck all exact bytes and fresh hardware identity at admission.

## Reproduced CPU evidence and blocking fault

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural8_parent_launch_v1 -q` passed **12/12**. `/usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural8_parent_launch_v1.py --dry-run` exited 0 and printed the fixed lease command, monitor-then-telemetry order, and receipt-before-support policy. No unit was started by either check.

The normal path saves `lease_invocation.json` create-only before support launch. The exceptional path wraps every action after `lease_run.py`, recovers the GPU invocation from `launch.json`, and stops only a unit whose invocation, PID and cgroup match. It records `unresolved_live_lease` if ownership cannot be shown. It can also recover support ownership when a successful `systemd-run` **returns** but a subsequent state write fails. These are meaningful improvements over NATURAL7.

The unresolved gap is inside the support command itself. `result = ops.run(command, 15)` occurs before `state["support"][kind]` is assigned. If `subprocess.run` raises `TimeoutExpired` or another exception after systemd accepted the unit but before the caller receives stdout/stderr, the exception handler sees no support record, does not inspect that exact support-unit name, and does not set `unresolved_support`. I injected this timing with a private fake `Ops`: the lease produced a valid GPU launch receipt, the monitor command made `grpo-lab-vllm30v2natural8-monitor.service` active, then raised `TimeoutExpired`. The helper wrote `status=post_lease_failure` and stopped the exact owned GPU unit, but **left the fake monitor active** and had no `unresolved_support` field. The test used no real systemd, GPU, or lease. A telemetry launch has the same window after a monitor has started.

**Required repair:** before each support spawn, persist an attempted-unit record. On any spawn exception, inspect the named unit and either establish exact invocation/PID/cgroup ownership from independent saved evidence before stopping it, or record `unresolved_support` and require parent reconciliation. Never stop on unit name alone. Add a CPU fault test in which the support unit becomes active and its launch call times out; require either exact-owned cleanup or durable unresolved status. Preserve the create-only outer receipt, NATURAL7 pre-support cleanup, and command pins. A source/manifest/control/test hash refresh and independent rereview are needed before launch.

## Resource and result scope

The manifest and resolved support plan specify the exact local Gemma4-31B QAT W4A16 checkpoint, zero loaded adapter with rank-32 serving capacity, PP3 physical RTX 5090 GPUs **0/1/5** and fixed UUIDs, port 8023, configured 65,536 context, one sequence, and one archived task **#5 (`fastapi_14301`)** natural token. They request 8 CPU threads, 32 GiB host RAM estimate plus 32 GiB reserve, 27.5 GiB estimated peak plus 2 GiB reserve per GPU, 100 GiB minimum free disk, 2 GiB output quota, no Docker slot, zero cgroup swap, `RuntimeMaxSec=900`, and `TimeoutStopSec=90`. The declared 1,000-second terminal estimate adds a 10-second reconciliation margin and budgets **3,000 reserved RTX 5090 GPU-seconds**. These are proposed limits, not measured NATURAL8 consumption.

The parent command would be `/usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural8_parent_launch_v1.py --execute`, after independent acceptance and fresh shared resource reconciliation. No NATURAL8 natural token has run. Even a later successful one-token receipt would not establish an SRE task solution, K=6 verifier-binary group, rank-32 optimizer/update/resume, compaction, or the required 32,768-input plus 32,768-output call.
