# NATURAL8 post-lease cleanup and control pin: CPU candidate

**Status:** Fresh versioned CPU package for independent rereview. No GPU, Docker task, service, lease, monitor, telemetry unit, or actor was launched by this implementation. NATURAL7 is frozen and remains independently rejected.

## Repair against the NATURAL7 review

- The new parent helper places **every operation after the shared lease call** inside one failure handler: the create-only `lease_invocation.json` write, `launch.json` read and validation, lease-stdout parse, live GPU identity check, initial support-state write, and monitor/telemetry launch and health checks. It still writes the exact outer command, stdout, stderr, and return code before any support process starts and preserves the shared helper's `launch.json`.
- On failure it reconstructs ownership from the saved `launch.json` systemd invocation ID, the lease stdout PID when valid, and the current unit's invocation/PID/cgroup. It stops only an identity-matched GPU service and identity-matched support units. If those facts cannot prove ownership, it records `unresolved_live_lease` or `unresolved_support` and does **not** stop a possibly unrelated unit. It saves the failure and cleanup result to `parent_support_launch.json`, falling back to a create-only `parent_launch_failure.json` and stderr if the primary write fails. The persistent shared lease still requires root reconciliation before a replacement launch.
- The parent preflight pins a canonical SHA256 of the **entire external controls plan**, normalizing only `parent_launch_helper_source_sha256` to `<self>` to avoid a circular hash dependency. It checks that self source SHA separately. Exact canonical digests of the full monitor and telemetry argv arrays are pinned as additional executable-command checks. A changed `/bin/true` monitor command fails preflight even when the manifest hash is made self-consistent.
- The original user-facing requirements are unchanged: exact local Gemma4 QAT checkpoint, PP3 physical RTX 5090 GPUs 0/1/5, one archived task #5 `fastapi_14301` token, no loaded adapter but rank-32 serving capacity, vLLM V5, 65,536 configured context, zero swap, and an **estimated** 900 active + 90 stop + 10 reconciliation seconds = 3,000 reserved RTX 5090 GPU-seconds. This remains a serving diagnostic, not a verified SRE episode or GRPO update.

## CPU evidence

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural8_parent_launch_v1 -v`: **12 passed** in 1.941 seconds. Fault injections cover mismatched `launch.json`, failed outer-receipt write, malformed lease stdout, stale GPU identity, failed initial support-state write, telemetry failure, and mutated monitor command. In the stale-identity case no stop command is issued and unresolved ownership is recorded.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural8_parent_launch_v1.py --dry-run`: **passed** and reported only the lease command, support order, and receipt-before-support rule.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural8_resident_launcher_v1.py --dry-run`: **passed** for the fresh root and local QAT identity; no model or long context was executed.
- Combined NATURAL4, NATURAL5, NATURAL7, NATURAL8, and V5 warmup CPU regression suite: **39 passed** in 13.609 seconds. The live NATURAL6 package has a historical prelaunch-only assertion invalidated by its subsequent launch and was left unchanged.

## Exact-byte review anchors

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `configs/vllm30_v2_natural8_contract_v1.json` | `17cfa346e34d018abe28a702dab12308d046cb095d83b124c6bdbbeba4bba9c5` |
| `experiments/VLLM30V2NATURAL8/manifest.json` | `e993e405a24779d42b22d7d916aac88810becf9aa8aecd9d30f13b15c75ab7b1` |
| `experiments/VLLM30V2NATURAL8/actor_control_plan.json` | `f7e05b442439013980ff07a45df72cba02e80584d49d595e1d1989dffa4223f1` |
| `experiments/VLLM30V2NATURAL8/live_gates_plan.json` | `f42d4718c2a09441527a5a8a549796bb0eca628a43b3f7addba995470354f0a3` |
| `experiments/VLLM30V2NATURAL8/external_controls_plan.json` | `72f5bfe62083119be0b1cc118513e9c4a5fb887fad35e2d8993099ddaef720a6` |
| `adapters/vllm30_v2_natural8_resident_launcher_v1.py` | `af0e6724eb235f0d8123644625492f1d78f53f2022d7416a3a9057483bf6bc5c` |
| `adapters/vllm30_v2_natural8_actor_v1.py` | `742d44666e5ea191d06ffe36d8bb84da5699f230149c17e211` |
| `adapters/vllm30_v2_natural8_actor_admission_v1.py` | `68ff510b94ccf2e169a01f152a5c877ffbc35d7c3366305d924108f5b5943cc6` |
| `adapters/vllm30_v2_natural8_admission_guard_v1.py` | `803a9f59056e6c23b5ab1ac12f8b733423cfcd44a9e0350f1b1b6bb3648b5e77` |
| `adapters/vllm30_v2_natural8_live_witness_v1.py` | `3b31dc2b68cc7969b161fe01c2f199ed03105d391ca45ff1c7721f6a02be47bb` |
| `adapters/vllm30_v2_natural8_tmp_v1.py` | `f402259be4229c2fc2d26b9a7af970394ab3a2094ddc617c71f668442f9f1d17` |
| `orchestration/vllm30_v2_natural8_promotion_v1.py` | `89c1358d26c18f8e021a3cb8a3947e507cc4ff088c63298612e6400cc91bf879` |
| `orchestration/vllm30_v2_natural8_monitor_v1.py` | `334a4efb234704253d2586e6c73fcdc69ae37227e15bb6bb43a09fcf35545c6a` |
| `orchestration/vllm30_v2_natural8_parent_launch_v1.py` | `41812f97d4e26e77b714de4c2c4773b7f74095240b19661b124eed580565eecc` |
| `tests/test_vllm30_v2_natural8_parent_launch_v1.py` | `eea751453b746b85ecaa4da7705b8473d7e56ba325d411667373409a0f96492b` |

**Parent launch command after independent acceptance and fresh resource reconciliation:**

`/usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural8_parent_launch_v1.py --execute`

The exact result and resource cost must be measured if root authorizes that bounded diagnostic. A successful one-token receipt would not satisfy K=6 binary-reward training, compaction, or 32,768-input + 32,768-output qualification.
