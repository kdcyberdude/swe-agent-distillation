# NATURAL6 independent CPU prelaunch review

**Verdict: PASS for one prospective, parent-owned bounded RTX 5090 serving diagnostic, subject to fresh live resource reconciliation and use of the frozen guarded actor-admission command.** This closes the specific NATURAL5 executable-hash gap in a controlled lab workspace. No GPU, Docker, service, lease, model token, or task episode was launched during this review. The one-token result still cannot establish a K=6 GRPO update, compaction, or 32,768-input plus 32,768-output qualification.

## Checks performed

- Command from repository root: `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural5_budget_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural6_source_closure_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`. Result: **24 tests passed in 9.867 seconds**. Included source mutation/symlink rejection, checked admission target bytes, pinned package hashes, legacy/invalid stop-timeout behavior, and V5 warmup checks.
- Command: `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural6_resident_launcher_v1.py --dry-run`. Result: a read-only plan for the fresh NATURAL6 root, `/tmp/grpo-v2n6-u1000`, physical GPUs 0/1/5, the local QAT checkpoint, PP3, `max_model_len=65536`, and rank-32 serving capacity with zero loaded adapter. This is configuration evidence, not a tested 65,536-token call.
- Separate CUDA-hidden inline probe called `monitor.require_gate_sources()` and `guard.checked_admission_bytes()` on the frozen plan. It read a temporary Python file, changed its pathname contents after hashing, and executed the saved checked byte string; the result remained the original value. A mocked changed witness hash caused `require_gate_sources()` to raise. `systemd_command()` contained `TimeoutStopSec=90`. Output: `guard_checked_bytes_survive_path_rewrite=1 witness_mismatch_rejected=1 timeout_stop_exact=90`.
- Compared NATURAL6 against NATURAL5 sources with `diff -u`. The new monitor binds a literal frozen live-gates SHA, rechecks witness/admission/launcher/guard current hashes at startup via `bound_launch()`, before both pre/post witness subprocesses, and each monitor tick while waiting for parent admission. The frozen `actor_admission_command` points to the new admission guard. That guard checks the live-gates plan, witness, launcher, its own outer-control hash, exact target command, and admission target source; it compiles and executes the **same bytes** read from the target via `O_NOFOLLOW` before any admission receipt can be written. The old direct target command is retained only as an identity reference.
- The NATURAL6 manifest/contract/outer controls carry `RuntimeMaxSec=900`, explicit `TimeoutStopSec=90`, and a **1,000-second / 3,000 reserved RTX 5090 GPU-second terminal reservation estimate** including 10 seconds for reconciliation. The core service, actor, monitor, and telemetry commands all specify `MemorySwapMax=0`. The service has 2 GiB selected-GPU reserve, 300-second resident readiness and 500-second actor admission cutoffs, one actor with 360-second runtime, post-attestation and exact-stop rules, and no Docker slot. An overrun is possible if kernel or systemd cleanup outlasts the estimate; parent must measure terminal cgroup reconciliation and record it.
- The actor still uses the hash-pinned archived task #5 (`fastapi_14301`) first prompt, requires the live `/tokenize` response to match its 1,302 IDs, changes only `max_tokens` from 1,024 to one, and joins one sampled worker/native/HTTP token and raw score. It does not reset or run a Docker task. This is a serving diagnostic, not a verifier result or fresh episode. Source-pinned V5 warmup and selected QAT resident witnesses remain separate live gates.

## Remaining live admission conditions

1. Parent must use `live_gates_plan.json`'s **guarded** `actor_admission_command`, never call `actor_admission_target_command` directly. Confirm the source and control hashes below immediately before launch and maintain no concurrent edits to these files during the lease. The monitor itself enforces its runtime pins; the parent action is required for the guard route.
2. Reconcile active leases, selected-GPU compute processes and UUIDs, port 8023, CPU/RAM/disk headroom, related Goal 3 jobs, and unrelated GPU 6 before the shared lease. Parent owns exact systemd launch, telemetry, actor, and stop; preserve the 1,000-second estimated terminal reservation in scheduling.
3. Require live V5 warmup completion without actor receipts, three all-PP resident promotions before actor, one real natural task prompt/token/score join, three native-finish selected-byte receipts, successful post attestation, and terminal exact-unit/cgroup/TMP reconciliation. Record any failure without treating a model load or `/tokenize` response as a successful capture.

The pre/post witness path is hashed immediately before `subprocess.run`/`Popen`, which reopens that path. This is adequate for the controlled no-concurrent-edit lease specified above, but it is not an adversarially race-free immutable-FD execution guarantee. The actor admission target, by contrast, is compiled from the exact checked bytes. This limitation must remain explicit in the launch record.

## Exact reviewed hashes

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `orchestration/lease_run.py` | `0881acc8a8cc318af54db35d693a2aacb05180ec9928511b00cb381afc51c307` |
| `configs/vllm30_v2_natural6_contract_v1.json` | `762dd09fa1919fdd516b4629e8d8f4a3c30004af88f6c8b3ecec6e4b2db023b2` |
| `experiments/VLLM30V2NATURAL6/manifest.json` | `7ff3d49c3ff2b1f990d3bc61065fb204ddc8a8ffdb1aee70098e2ada93ac0955` |
| `experiments/VLLM30V2NATURAL6/actor_control_plan.json` | `5267da8d6112b82fb269512b0f337889392057fe7f656b6b81b2c70f06162b9b` |
| `experiments/VLLM30V2NATURAL6/live_gates_plan.json` | `16249dfc82e7666894538d16781a753101e4c543993457d9a46a79ba6ac223d8` |
| `experiments/VLLM30V2NATURAL6/external_controls_plan.json` | `f87923b4bb6cc165461b727fa0db3d29317be4aa7908a9e8fdd15188e4eb18c0` |
| `adapters/vllm30_v2_natural6_resident_launcher_v1.py` | `5133fb72fced3986c1d61c0e389018a60a8f509641be41ad51dc62e49c6ab431` |
| `adapters/vllm30_v2_natural6_actor_v1.py` | `814ce8a662e06c091ef37ba87b8c99bf05fbce7fabd9276319d234565e4d0745` |
| `adapters/vllm30_v2_natural6_actor_admission_v1.py` | `3cfe98ed4f2415cbec3174fda61b56c25682e3447d5fb5b9b184ba2406d560a4` |
| `adapters/vllm30_v2_natural6_admission_guard_v1.py` | `08f44c0bf9b45e6d7834c4d29db1c661976904834db1ac26d3b743747e2bd1fe` |
| `adapters/vllm30_v2_natural6_live_witness_v1.py` | `ff94d8d34e6235c7d0396f8755a529f04b0b3fdfa99974cfd61426136e9a424a` |
| `adapters/vllm30_v2_natural6_tmp_v1.py` | `a72b310d4d93f7baf690460fd520e6f6fa95f948c0f2882105fb459306e3fe47` |
| `orchestration/vllm30_v2_natural6_promotion_v1.py` | `2ac64263c09d41cacd219f4553442e11253aeefa0b92d3c309ead9fbacb6b514` |
| `orchestration/vllm30_v2_natural6_monitor_v1.py` | `98ebd18045cce018c874e5ad8109aa14d001e614682b1e9fce86de167732bed6` |
| `tests/test_vllm30_v2_natural6_source_closure_v1.py` | `8f6406cd6039f199340448207331f2a3d0495fefc4c65428516bb416631aa0fb` |

The separate paper-reproduction completion gates remain open: actual six independent clean-state rollouts with verifier-binary group advantages, rank-32 LoRA update, adapter sync/resume, held-out evaluation, compaction, and the combined 65,536-token call.
