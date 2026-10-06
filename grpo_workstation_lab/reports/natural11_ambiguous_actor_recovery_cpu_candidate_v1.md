# VLLM30V2NATURAL11 CPU candidate

**Status:** new versioned package for independent prelaunch review. No NATURAL11 GPU, actor, Docker, service, or lease has launched.

NATURAL9 passed all three resident receipts and pre-request attestation, then stopped at `actor_admission_500s_timeout` without an actor. NATURAL10 moved admission and one actor launch into the owned monitor, but independent CPU fault injection found an unsafe ambiguous-launch recovery: after `systemd-run` timed out, a foreign same-name, same-command actor could be claimed and stopped without a returned invocation. NATURAL10 remains frozen and failed (`reports/natural10_independent_prelaunch_review_v1.md`).

NATURAL11 preserves NATURAL10 automatic promotion-to-admission-to-one-actor flow. Its monitor records a durable launch attempt before `systemd-run`. If launch returns successfully, the monitor saves the returned invocation and verifies the exact actor PID, start ticks, cgroup, and source-bound command. If a restart sees an active actor but no saved exact returned invocation, it records `actor_cleanup_unresolved.json` and never stops that actor. It stops only the exact owned server. `orchestration/vllm30_v2_natural11_terminal_v1.py --check` refuses a clean terminal result while ownership remains unresolved; the parent must retain selected GPU/port lease exclusion until independent actor-unit reconciliation. An inactive or absent unit after an ambiguous call is still unresolved, because a delayed creation could follow that snapshot. A previously returned exact invocation may be reconciled as terminal only when the same invocation is visible and its cgroup is empty. No retry is allowed.

Exact package paths: `experiments/VLLM30V2NATURAL11/manifest.json`, `external_controls_plan.json`, `live_gates_plan.json`, `actor_control_plan.json`, `proposal.json`; `configs/vllm30_v2_natural11_contract_v1.json`. The proposal pins all 17 new source and plan files. Fresh CPU rehash of the 23,265,352,448-byte local QAT weight file matched `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`, with inode/size/mtime captured in `model_full_hash_preflight.json`.

The 900-second service active cap, 90-second stop cap, 500-second actor admission cap, 360-second actor cap, 300-second all-rank promotion cutoff, one natural task-#5 token, physical RTX5090 GPUs 0/1/5, zero Docker, zero adapter, and rank-32 serving cap are unchanged. GPU6 remains excluded. The parent retains sole authority for any live GPU admission and must obtain independent exact-byte review, fresh resource reconciliation, terminal telemetry and cgroup evidence. A one-token serving probe cannot qualify K6 GRPO, update, task outcome, compaction, or the 65,536-token combined target.

CPU commands, run with no visible CUDA devices:

```sh
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_vllm30_v2_natural11_parent_launch_v1.py
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural11_resident_launcher_v1.py --dry-run
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural11_parent_launch_v1.py --dry-run
```

Observed: 20 tests passed; both dry-runs passed. Tests include automatic start, exact three-rank promotion, stale/mismatched receipt and source rejection, admission/start restart no-retry, same-name/same-command foreign race, delayed creation after an inactive snapshot, recovery only with the returned invocation, and terminal unresolved rejection. The NATURAL10 failed fault is retained as historical evidence; no NATURAL11 live outcome is claimed.
