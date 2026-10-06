# OpenScience real task V7 independent CPU review

**Decision: BLOCK reusable V7 code for live task admission.** The versioned service binding rejects the requested service faults, and the frozen 23-test suite passes, but two additional CPU injections show that task and Docker ownership can turn over without a fail-closed result. This review does not approve a QATSERVICEV5 task manifest or live service. The saved V4 task [manifest](../experiments/OPENSCIENCEREALTASKV7_LEASE/manifest.json) is a non-launchable diagnostic after the host reboot. No GPU, Docker container, systemd unit, model request, OpenScience task, or verifier was launched for this review.

## Frozen inputs and successful CPU checks

I read the root/lab instructions, campaign and lab goals/status, the [V7 candidate](openscience_real_task_v7_qat_binding_cpu_candidate.md), [V6 independent CPU review](openscience_real_task_v6_independent_cpu_review_v1.md), and [QATSERVICEV4 host-reset audit](../../grpo_workstation_lab/reports/qatservicev4_host_reset_independent_audit_v1.md). The latter classifies the promoted V4 service as interrupted by reboot before any observed model request or task; its old promotion is not a live witness.

SHA256 rechecks match the V7 candidate exactly:

| Frozen file | SHA256 |
| --- | --- |
| `adapters/openscience_live_qat_v7.py` | `bd9b46c2ef956519d5df5289f22d3cda3a1e388034dd937954a7af36df7e2ef4` |
| `adapters/run_one_openscience_v7.py` | `e00d23b8f95b92c379f5ed9bf00946fd1cb7ea1cf89f0a255683b3fa2d8b27bd` |
| `tests/test_run_one_openscience_v7.py` | `1654169d8e0136485cbe6cd721bf9934785df739fef28d18220af27b11c6f677` |
| `experiments/OPENSCIENCEREALTASKV7_LEASE/manifest.json` | `13313379db4c9e0304d9e2516cba6ce3753716c929525206ed7b367d9f2c8013` |

The diagnostic manifest's V4 service-manifest SHA256 and three source SHA256 pins also match the current V4 files. These hashes establish byte identity, not live eligibility. The manifest status remains `cpu_diagnostic_only_v4_one_shot_lost_to_reboot_not_launchable`.

With `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''`, `uv run --no-project --python benchmarks/.venv/bin/python -m unittest openscience_workstation_lab.tests.test_run_one_openscience_v7 -q` returned **23 tests, OK**. The static V7 runner dry-run with the saved V4 fixture returned `dry_run=true`, canonical **#9 `fastapi_14492`** (also `benchmarks/task_ids.json[8]`), local `gemma-4-31b-it-qat-w4a16-ct`, `http://127.0.0.1:8023/v1`, and `service_attestation_status=not_checked_in_dry_run`. It created no episode output. The dry-run's source gate passed against the pinned native CLI, relay, benchmark import, image identity, and source revision `f1bdf2524cd28f5e0f33641fc5cd38eee2a7ca58`.

Code inspection confirms the intended three-step/2,048-output-token, 360-second actor smoke under a 3,600-second task lease, with 90 seconds required remaining for stop. The actor command requests one network-none Docker slot, seven exact mounts, no Docker socket or devices, 2 CPUs, 8 GiB memory/swap, and 128 PIDs. It reuses the frozen task reset and existing verifier, stages hidden `test_patch` only after actor cleanup, and records verifier outcome rather than treating an actor exit as a pass. These are source-backed contracts, not a live task result. Evaluation calls remain outside GRPO behavior-density qualification.

## Fault injections

I used the suite's synthetic service fixture and temporary directories, with CUDA hidden, to mutate one field at a time and call `live.attest`. All of these were rejected before a Docker launch: QATSERVICEV3 in place of V4; wrong task-bound service-manifest digest; an added/wrong service source path; a promotion whose attestation hash no longer matches; live invocation A→B; insufficient remaining service lifetime; and the V4 diagnostic status. Existing tests also reject absent promotion or task/service lease, changed source digest, async serving, and changed Docker marker/inspect fields. A synthetic V5 fixture passes only the versioned binding contract; no V5 implementation or live promotion was assessed.

Two further injections **were accepted**:

1. **Task lease is not bound to the task process.** In the otherwise passing synthetic fixture I set the task lease's `main_pid_at_launch` to `"999"`, while leaving the task unit active. `live.attest(plan)` still returned the accepted service identity. [The gate](../adapters/openscience_live_qat_v7.py) checks the task row's ID, unit, Docker slot and unit `ActiveState`, but never compares its recorded PID, invocation, start ticks, or cgroup to the running task process. An old or foreign task lease with the same unit name can therefore satisfy this part of the admission check. The service lease has a main-PID comparison; the task lease does not.
2. **Confirmed actor cleanup accepts a replacement Docker ID.** I set `record["actor_container_id"]` to 64 `a` characters, then made `inspect_owned` return a same-name/same-marker, otherwise valid 64-`b` ID, followed by absence. `reconcile_attempt(..., launch_confirmed=True)` called `docker rm -f` on **B** and left `record["status"]="running"`. [The cleanup path](../adapters/run_one_openscience_v7.py) validates the current name/marker/image/mounts but never compares the inspected ID with the already confirmed actor ID. It can remove and report cleanup of a replacement container rather than fail closed on identity turnover. The existing turnover test changes the marker, so it does not catch same-marker ID replacement.

The injections used mocks and temporary files only; they establish a reachable code path, not that such turnover occurred on the host. The Docker gap breaks the adapter's exact-owned cleanup claim and can permit verifier staging after an unrecognized actor replacement. The task-lease gap weakens the one-slot ownership guarantee. Both warrant a versioned repair and new CPU fault tests before a live task is admitted.

## Next gate

Repair and independently review the task-unit/lease identity check and confirmed Docker-ID cleanup check in a new frozen code candidate. Then separately freeze and review a new V5-specific task manifest and exact live service files/receipts, perform fresh parent resource admission, and only then consider one bounded task/verifier run. The V4 diagnostic manifest must remain unlaunchable. No real OpenScience resolution, service terminal cleanup, pass rate, or 65,536-token request is established here.
