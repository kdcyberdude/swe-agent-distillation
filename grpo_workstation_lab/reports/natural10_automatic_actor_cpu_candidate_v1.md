# VLLM30V2NATURAL10 CPU candidate

**Status:** prepared for independent exact-byte review; no NATURAL10 GPU, actor, Docker, service, or lease has launched.

## Reason and controlled change

NATURAL9 ended `terminal_reconciled_without_actor_token` because the parent did not run admission by the monitor's 500-second cutoff. Its three resident receipts and pre-request attestation passed, but it saved no actor admission or actor-start receipt. The observed service ran about 506.6 seconds and reserved about 1,886.9 RTX5090 GPU-seconds through reconciliation (`experiments/VLLM30V2NATURAL9/parent_terminal_summary.json`).

NATURAL10 keeps the NATURAL9 QAT PP3 one-token task-#5 probe and makes the owned monitor run the pinned admission command immediately after exact three-rank promotion. After the create-only admission receipt is bound to the same server invocation, main PID, start ticks, promotion and pre-attestation, the monitor starts the single pinned actor systemd unit. It reserves each operation with a durable create-only attempt receipt before invoking an external command. A restart never repeats admission or actor spawn. If `systemd-run` times out after creating the actor, the monitor stops only a unit whose invocation, PID, cgroup, start ticks, and `/proc` command line prove it owns the pinned actor. Otherwise `actor_cleanup_unresolved.json` remains a hard terminal gate. The parent does not launch an actor.

The copied NATURAL9 source and controls are versioned under NATURAL10 paths. `orchestration/vllm30_v2_natural10_terminal_v1.py --check` rejects unresolved actor cleanup, changed invocations, and live service or actor cgroups before a clean terminal claim. The parent must also complete fresh resource reconciliation, telemetry, and private TMP cleanup after cgroup exit. The 900-second active cap, 90-second stop cap, 500-second admission cap, 360-second actor cap, 300-second promotion cutoff, one attempt, selected physical RTX5090 GPUs 0/1/5, port 8023, zero Docker, zero adapter, and rank-32 serving capacity are unchanged. GPU6 is excluded.

## Frozen proposal

- Manifest: `experiments/VLLM30V2NATURAL10/manifest.json`
- Exact controls: `experiments/VLLM30V2NATURAL10/external_controls_plan.json`
- Live gates: `experiments/VLLM30V2NATURAL10/live_gates_plan.json`
- Proposal: `experiments/VLLM30V2NATURAL10/proposal.json`
- Actor plan: `experiments/VLLM30V2NATURAL10/actor_control_plan.json`
- Contract: `configs/vllm30_v2_natural10_contract_v1.json`

The proposal file pins every new source and plan SHA-256. The full 23,265,352,448-byte local checkpoint was rehashed on this CPU pass and matched `1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20`; its current inode, size, and mtime are recorded in `model_full_hash_preflight.json`. The candidate preserves the 65,536-token configured server length but a one-token probe does not qualify the combined 32,768-input plus 32,768-output requirement, K6 GRPO, any reward or optimizer update, or SRE outcome.

## CPU verification

From the repository root:

```sh
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab/tests/test_vllm30_v2_natural10_parent_launch_v1.py
CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural10_resident_launcher_v1.py --dry-run
CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural10_parent_launch_v1.py --dry-run
```

Eighteen tests passed, including all-rank promotion, stale worker/receipt rejection, automatic admission and spawn, restart idempotency, interrupted admission no retry, timeout after actor creation, foreign-unit non-stop, terminal unresolved rejection, source digest mutation, parent support-launch fault cleanup, and current lease-control pins. Both dry-runs passed without starting units. Initial CPU tests found a stale monitor SHA after implementation; the package was refrozen and passed. An early test fixture accidentally wrote monitor receipts into the staged NATURAL10 root; those fixture receipts were removed, the fixture was isolated in a temporary directory, and the passing suite leaves no launch receipts.

Independent review and parent fresh live admission remain required before any GPU launch. No NATURAL10 token or empirical success is claimed.
