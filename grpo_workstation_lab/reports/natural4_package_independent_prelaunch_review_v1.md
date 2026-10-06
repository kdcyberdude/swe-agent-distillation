# NATURAL4 exact-package independent prelaunch review

**Verdict: FAIL for a prospective lease under the currently declared 900-second / 2,700 RTX 5090 GPU-second reservation ceiling.** The package passes the checked CPU source, task, identity, warmup, and all-PP gates, but its control plane does not enforce that advertised total reservation bound. No GPU, Docker, systemd service, or shared lease was started by this review.

## Scope and evidence

- Read root/lab instructions, goal/status/plan, NATURAL3 terminal audit, prior V5 CPU review, and the NATURAL4 implementation report. Inspected exact manifest, external/live/actor controls, launcher, actor, admission, promotion, monitor, witness, staged V5 sources, and installed vLLM 0.30 warmup/params sources.
- Command: `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`. Result: **12 tests passed, 9.677 seconds**.
- Command: `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural4_resident_launcher_v1.py --dry-run`. Result: returned a source-verified JSON plan with fresh NATURAL4 artifact root, private short TMP path, QAT model path, PP3 GPUs 0/1/5, 65,536 configured total context, rank-32 serving capacity with no adapter loaded, and no service launch.
- Independent CUDA-hidden inline fault probes called pure guards and used an isolated `tempfile.TemporaryDirectory`. `actor_start_guard` accepted one coherent synthetic binding and rejected five foreign server/actor PID, invocation, cgroup, or deadline cases. `require_parent_lease` rejected this non-owned process. `eligible` accepted a synthetic three-PP receipt set and rejected foreign invocation, elapsed 301 seconds, changed PP worker, and resident guard failure. Output: `actor_identity_faults_rejected=5 launch_without_owned_cgroup_rejected=1`; `all_pp_promotion_positive=1 foreign_invocation_deadline_worker_guard_rejected=4`. The earlier [V5 CPU review](natural4_warmup_boot_independent_review_v1.md) separately rejected nine altered warmup requests.
- SHA256 independently recomputed: `manifest.json` `2558482db9665907a556ea129910bcbff223b01c4213be495e318ddcc81908df`; `external_controls_plan.json` `e6043a925d4719dd6f20dffdf34ed225e18d594ec1653c05418f02aaa2f790dd`. Both match the frozen values supplied for this review.

## Blocking resource-budget discrepancy

`configs/vllm30_v2_natural4_contract_v1.json` declares `wall_seconds_max: 900` and `reserved_rtx5090_gpu_seconds_max: 2700`. The manifest gives the lease `timeout_seconds: 900`. `lease_run.py` converts this to systemd `RuntimeMaxSec=900`; `external_controls_plan.json` and `vllm30_v2_natural4_monitor_v1.py` let the monitor request stop as late as service elapsed 895 seconds. None sets `TimeoutStopSec`. The previous NATURAL3 unit reports `TimeoutStopUSec=1min 30s` and actually took about 90 seconds to drain after exact stop. Thus NATURAL4 could reserve selected GPUs until approximately 985 seconds after start, about 2,955 RTX 5090 GPU-seconds, even if the 895-second monitor stop occurs as planned. `RuntimeMaxSec=900` is an active-runtime backstop, not a terminal lease-duration guarantee. The frozen actor plan's `cleanup_reserve_seconds_min: 35` measures only from latest actor exit at elapsed 860 to monitor's 895 stop and does not cover the post attestor or the systemd stop drain.

**Minimum safe correction:** make `TimeoutStopSec` explicit in the service command and declare a terminal wall/GPU-seconds cap that includes the measured possible 90-second drain plus reconciliation margin, or shorten the service `RuntimeMaxSec`, monitor stop, actor admission/start/runtime cutoffs, and post-attestation window enough that stop drain plus margin fits a credible 900-second terminal envelope. Update the matching manifest, contract, plans, monitor binding, and tests as a new exact-byte package; record the changed cost cap rather than silently treating 900 seconds as total. Re-review those bytes before leasing GPUs. Monitor and telemetry helper units also omit `MemorySwapMax=0` while the core service and actor include it; account for those support processes explicitly if `memory_swap_max_bytes: 0` is intended for the whole experiment.

## Passed narrow gates and limitations

- The launcher checks pinned files and local QAT checkpoint identity, refuses `--execute` outside the exact systemd cgroup, exposes only GPUs 0/1/5, and uses a short private TMP path. The parent must still create/reconcile a fresh shared lease, check current GPUs/port/RAM/disk, and later clean that exact TMP directory only after terminal cgroup verification.
- The V5 source-pinned `_warmup_0_` exception has CPU evidence for no actor/worker/native receipts, while altered IDs or controls fail closed. The live startup path is untested. The monitor requires three matching resident receipts, all-PP promotion by 300 seconds, one actor start by 500 seconds, selected GPU free memory at least 2 GiB, exact service/actor identities, zero server and actor swap, and a post-request all-PP witness. It exact-stops only the owned invocation on attributable failures.
- The actor uses the hash-pinned archived task #5 (`fastapi_14301`) first prompt, verifies 1,302 live token IDs, changes only `max_tokens` from 1,024 to one, and sends one local `/v1/chat/completions` request. It does **not** start/reset a Docker task environment or execute a tool, so `docker_slots: 0` is coherent for this one-token serving diagnostic. The archived prompt is not a fresh clean-state episode; this experiment cannot produce a verified task outcome, K=6 group, or GRPO update.
- The monitor's post witness requires exactly three zero-adapter request and native-finish receipts, a single PP-last worker token, a native terminal and HTTP join, and unchanged selected resident samples. These are source/CPU contract checks; no real token, 65,536-token call, compaction, resume, or learning result has been observed.

## Reviewed package hashes

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `configs/vllm30_v2_natural4_contract_v1.json` | `e83ecff879ecf185f1a08336652b8ec2e1e55199142c755f8b90141623fdef6c` |
| `adapters/vllm30_v2_natural4_resident_launcher_v1.py` | `adee1d513f33751bb651ddf2be5cea4dd1be131df392115de8e905b135727441` |
| `adapters/vllm30_v2_natural4_actor_v1.py` | `5b6804fb778c18d2ecbbe6fc74b7b3e8862875ee2c4dc28d924242567267e19f` |
| `adapters/vllm30_v2_natural4_actor_admission_v1.py` | `4cc7afae386fa4cfe4e53d8543706e56dbd4fb21efea0463eefc1326e2ee77d6` |
| `adapters/vllm30_v2_natural4_live_witness_v1.py` | `57e6e4627df3739afba8972e51d88f2d623a393967f05890bcee28daba29ab88` |
| `adapters/vllm30_v2_natural4_tmp_v1.py` | `affb90089a35cb9cfdaa2bad5ae67a85a287ed25035996a0f3efb54d0008a5f7` |
| `orchestration/vllm30_v2_natural4_promotion_v1.py` | `56115f06941a6454afbbe7e04d8fb4e608a1b6f91b84c592eb9e9c734fdfc17f` |
| `orchestration/vllm30_v2_natural4_monitor_v1.py` | `445ab768e05436ba7adbe1e15583d6759e3f501733de9a1a2875689eeaa430fb` |
| `experiments/VLLM30V2NATURAL4/manifest.json` | `2558482db9665907a556ea129910bcbff223b01c4213be495e318ddcc81908df` |
| `experiments/VLLM30V2NATURAL4/model_full_hash_preflight.json` | `ca9ad67809e86a2eee5f735b7b0e9843706cb56369086df5ee84a1b999226fa6` |
| `experiments/VLLM30V2NATURAL4/actor_control_plan.json` | `d59dd790337f9925ef431460b4e9fb113f73c5aedb069740405206a7e296dee3` |
| `experiments/VLLM30V2NATURAL4/live_gates_plan.json` | `f159d69e469b323fa888b74f03055f3c77b31fbece62c884f927b27e5904ae98` |
| `experiments/VLLM30V2NATURAL4/external_controls_plan.json` | `e6043a925d4719dd6f20dffdf34ed225e18d594ec1653c05418f02aaa2f790dd` |
| `tests/test_vllm30_v2_natural4_package_v1.py` | `f393eaf9c4f5c8968a805244968ec9e57b932f62e69e5307d0274bfc9e74d7ff` |

The strongest supported action is a versioned cap/control correction and independent rereview, followed by a parent-owned value-of-information and fresh-resource decision. This review does not admit a NATURAL4 GPU lease.
