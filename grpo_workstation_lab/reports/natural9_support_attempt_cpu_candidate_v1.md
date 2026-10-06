# NATURAL9 support-spawn ownership repair: CPU candidate

**Status:** Fresh versioned CPU package for independent exact-byte review. No GPU, Docker task, service, lease, monitor, telemetry unit, or actor was launched here. NATURAL8 and its independent FAIL report remain frozen.

## Narrow repair

The NATURAL8 evaluator reproduced a support `systemd-run` timeout after a unit became active but before its invocation ID returned. NATURAL8 stopped the exact GPU service but left the active support unit unrecorded. NATURAL9 persists `support[kind] = {status: spawn_attempted, unit, argv}` **before** each monitor and telemetry spawn. On every exception, it inspects each attempted unit. If a returned invocation ID plus current PID/cgroup establishes ownership, it exact-stops it. If the spawn produced no trustworthy invocation receipt, it records the unit, observed systemd properties (when available), and reason in durable `unresolved_support`. It never stops a support unit by name alone. The parent must reconcile any unresolved unit before scheduling another job.

The existing NATURAL8 post-lease cleanup, create-only outer lease receipt before support, canonical external-controls digest, exact monitor/telemetry command digests, guarded actor admission, and source SHA checks carry forward. This fresh ID preserves the local Gemma4-31B QAT W4A16 checkpoint, vLLM V5, PP3 physical RTX 5090 GPUs 0/1/5, one archived task #5 `fastapi_14301` token, zero loaded adapter with rank-32 serving capacity, configured 65,536 total context, zero swap, no Docker slot, and the **estimated** 900 active + 90 stop + 10 reconciliation seconds = 3,000 reserved RTX 5090 GPU-seconds. It is a serving diagnostic only.

## CPU evidence

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural9_parent_launch_v1 -q`: **12 passed** in 4.238 seconds. The test methods cover successful ordering; receipt write/read; missing, malformed, or mismatched `launch.json`; malformed lease stdout; stale GPU identity; initial support-state write; both monitor and telemetry timeout **after** fake unit creation; both support identity mismatches; both support health changes; and telemetry return failure. After each failure, every fake unit still active is asserted to appear explicitly as unresolved. The timeout cases verify that `spawn_attempted` was saved before `Ops.run` and no support unit was stopped by name.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural9_parent_launch_v1.py --dry-run`: **passed**; read-only preflight reported the resolved lease command, monitor then telemetry order, and outer receipt before support.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural9_resident_launcher_v1.py --dry-run`: **passed**; exact local QAT identity and fresh private paths checked without model load.

## Exact review anchors

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `configs/vllm30_v2_natural9_contract_v1.json` | `053e6b247b7cf8334d5e5dab3a4268aedec979c4aa28de40967a6b30ce12b09c` |
| `experiments/VLLM30V2NATURAL9/manifest.json` | `7460b39212e0e164788ae02ef4375e16469eb7bd7ea128cd98f79ce3408af36e` |
| `experiments/VLLM30V2NATURAL9/actor_control_plan.json` | `92dc1d35f3b2681a6d204606928cd12e2f69ed15c887492ce858d29143ded156` |
| `experiments/VLLM30V2NATURAL9/live_gates_plan.json` | `a0566a2a65358f024dd5529ea59a6a65af5d33f22e892565ceacc4cd0d4ba243` |
| `experiments/VLLM30V2NATURAL9/external_controls_plan.json` | `8a368978b4f3708762f9566a81286bb60d11c797b9e9e84bfe1d705cb7c9d07c` |
| `adapters/vllm30_v2_natural9_resident_launcher_v1.py` | `019745a2cd8ab32d35f0f33d2ba773a05db064d9230d98f7391ede59d155467c` |
| `adapters/vllm30_v2_natural9_actor_v1.py` | `fa641d8faaebad8fc534d4581aa44281e445c42048cd6bbd5296332e8bbb2c52` |
| `adapters/vllm30_v2_natural9_actor_admission_v1.py` | `a665791836bb3bba37b9b15c80e81eea2d3dcb23cc39889e21eff717ccb53f8f` |
| `adapters/vllm30_v2_natural9_admission_guard_v1.py` | `88054518bd3b95a82e0fe438c1a39ada8a2fe5fd598db11eeff99dc693439846` |
| `adapters/vllm30_v2_natural9_live_witness_v1.py` | `638dc60e3b79d334a074ec65ac6ff6d190629d021973651f9346289007eed26d` |
| `adapters/vllm30_v2_natural9_tmp_v1.py` | `d1d157cd2370c89a3bcbd4a4b4c4bd1a674ea20ceac8162ee29a5c83bc65bf3d` |
| `orchestration/vllm30_v2_natural9_promotion_v1.py` | `a3718cf068abc956f9c20d913e0314f00e43464cae3664badd4954c8e08b0e3b` |
| `orchestration/vllm30_v2_natural9_monitor_v1.py` | `4f0cf713c1ecd45035c66fa0cdcfa1473db1861919fb84dfb9fd0115e8889752` |
| `orchestration/vllm30_v2_natural9_parent_launch_v1.py` | `7d4bbd5940fd8062e267ad0ffe70e81302d1e1a4e28f63de74dabed3657f1651` |
| `tests/test_vllm30_v2_natural9_parent_launch_v1.py` | `9d951d0a8dc02f83aaf2807b2068c284ff2a8d364bfcca3b705fec2ad01940c9` |

**Parent command after independent acceptance and fresh resource reconciliation:**

`/usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural9_parent_launch_v1.py --execute`

Any live result must be measured and reconciled. Even a successful one-token receipt would not establish a verified task episode, six-rollout binary-reward GRPO group, rank-32 update/resume, compaction, or 32,768-input + 32,768-output qualification.
