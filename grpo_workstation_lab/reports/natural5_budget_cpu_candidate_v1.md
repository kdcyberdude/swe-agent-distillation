# NATURAL5 terminal reservation correction: CPU candidate

**Status:** CPU prepared for independent exact-byte review. No GPU, Docker task, service, actor, lease, or policy token was launched here. Parent retains launch authority. The reviewed NATURAL4 files remain unchanged.

## Change and accounting

- `orchestration/lease_run.py` now accepts an optional integer `resource_request.timeout_stop_seconds` in 1–600. It validates the value before creating an artifact or lease and emits `--property=TimeoutStopSec=N`. Manifests omitting it produce the previous command shape. The systemd service still has `KillMode=control-group`, `MemorySwapMax=0`, and the same CPU/RAM limits.
- The fresh `VLLM30V2NATURAL5` package retains the exact local QAT checkpoint, vLLM 0.30, PP3 physical 5090 GPUs 0/1/5, zero loaded adapter with rank-32 serving capacity, one archived #5 `fastapi_14301` token, configured 65,536 total context, and the existing readiness/actor/post-attestation cutoffs. It is a serving diagnostic, not an SRE episode or a training update.
- The manifest keeps `RuntimeMaxSec=900` and adds `TimeoutStopSec=90`. The new contract and external plan reserve an **estimated terminal 1,000 seconds**, or **3,000 reserved RTX 5090 GPU-seconds**: 900 active + 90 stop + 10 parent reconciliation margin. This replaces the rejected NATURAL4 claim that 900 active seconds were a terminal cap. Parent must measure from lease start to terminal cgroup reconciliation and record any overrun; the 10-second margin is an estimate, not a hard guarantee against uninterruptible kernel work.
- Support monitor and telemetry commands in the new external plan explicitly set `MemorySwapMax=0`. The monitor validates their presence along with the full manifest/contract/source/command hash binding. The actor retains its own zero-swap property.
- The checkpoint full-file hash marker is reused byte-for-byte from NATURAL4. The launcher checks the current weight device, inode, size, mtime, path, and recorded SHA against that marker; it does not claim a new 23-GB hash. Reused V5 warmup/clock/patch sources remain separately pinned.

## CPU verification

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural5_budget_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`: **17 passed** in 9.781 seconds. The new test checks emitted service properties, 1,000/3,000 reservation fields, support-unit zero swap, source hashes, an unchanged legacy command when the optional key is absent, and six malformed optional stop values.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural5_resident_launcher_v1.py --dry-run`: **passed**. It reported the fresh artifact root, private `/tmp/grpo-v2n5-u1000`, GPUs 0/1/5, configured 65,536 total context, exact QAT weight identity marker, and rank-32 serving cap with no adapter loaded.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m compileall -q` on the seven new Python sources and modified lease helper: **passed**.

## Exact review anchors

| File | SHA256 |
|---|---|
| `orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `configs/vllm30_v2_natural5_contract_v1.json` | `5128c3288c97707d2baaacb6ece79c54a68def6b8fcdc1fcaa557e49640ef360` |
| `experiments/VLLM30V2NATURAL5/manifest.json` | `357f78032a5bbbf60e6ed3b2e1d7c5039469fe37bf38f1d58334e1d78d8cd47f` |
| `experiments/VLLM30V2NATURAL5/actor_control_plan.json` | `eb2272ddc3206042f77ac4ca55f4b32b03cc96a421ba7c9991d2aa9d1634b326` |
| `experiments/VLLM30V2NATURAL5/live_gates_plan.json` | `8fcf113047019b944a8d4180c5da0ec5f531f1487ad8af125e0a2156714251c5` |
| `experiments/VLLM30V2NATURAL5/external_controls_plan.json` | `27880d0480f61de5582fe6ff73f88dae2202227573ca4b05f6fe022e587c9e74` |
| `adapters/vllm30_v2_natural5_resident_launcher_v1.py` | `119cce7903ad64ea4918c761676b60a834fdda026a01f6736913c050328ba815` |
| `adapters/vllm30_v2_natural5_actor_v1.py` | `55aafc24d8e0369a005278d28e37837a29eec5ad7e71c475accbdc97940e72e6` |
| `adapters/vllm30_v2_natural5_actor_admission_v1.py` | `08289f5a71f9d75f5393546be74356ef5b5ec94275011f62914b001bbc0a711d` |
| `adapters/vllm30_v2_natural5_live_witness_v1.py` | `809f87c94ed12441b6460d2576cba2abd5199648614d11e4ac8a5b4d35a50792` |
| `adapters/vllm30_v2_natural5_tmp_v1.py` | `c4cbff57fab5c248b2cf35453c4ac76180792496ccf0d9ccf36af49d38f1824d` |
| `orchestration/vllm30_v2_natural5_promotion_v1.py` | `301505ab305f6c7d7997a3e52a81c2c2a74158b8840b818e1594bc0b8639a360` |
| `orchestration/vllm30_v2_natural5_monitor_v1.py` | `011f6ce33b4d284c5b1fe3d16d9e91b72042916c83bce5396c6616c936c773bf` |
| `tests/test_vllm30_v2_natural5_budget_v1.py` | `4ee31708115d6504b89cdd5c742cd497cec67fbdef2f6f7d316e36b4c0630f0c` |

The independent reviewer should check the terminal budget math, `systemd_command` compatibility, source/plan hash graph, exact service identity, support-unit launch commands, and whether a one-token diagnostic still has enough value to justify a fresh lease. Live admission requires fresh resource reconciliation.
