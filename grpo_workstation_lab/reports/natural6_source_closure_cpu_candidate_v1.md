# NATURAL6 exact-source closure: CPU candidate

**Status:** Fresh versioned CPU candidate for independent prelaunch review. No GPU, Docker task, service, actor, lease, or model token was run. NATURAL5 and its independent FAIL report remain unchanged.

## Repair

- `VLLM30V2NATURAL6` retains the NATURAL5 QAT checkpoint, vLLM V5 stage, PP3 physical 5090 GPUs 0/1/5, archived #5 `fastapi_14301` one-token diagnostic, zero loaded adapter with rank-32 serving capacity, 65,536 configured total context, and 900-second active + 90-second stop + 10-second reconciliation reservation estimate. It does not produce a fresh SRE episode, K=6 group, reward, or update.
- The monitor now pins the live-gates plan SHA in its executable source and calls `require_gate_sources()` at startup, immediately before each pre/post witness invocation, and while waiting for parent actor admission. This function checks the current witness and admission executable SHA values against the frozen plan, plus the launcher and admission guard against pinned source hashes. Any mismatch raises before the witness subprocess or actor admission can be accepted.
- Parent's frozen `actor_admission_command` now invokes `adapters/vllm30_v2_natural6_admission_guard_v1.py`. It checks its own current SHA against the outer controls, the frozen live-gates SHA, the current witness and launcher hashes, the exact target command, and the admission script SHA. It compiles and executes the **same checked admission byte string** in process, so the target script is not reopened after hashing. A mismatched source fails before writing `actor_admission.json`. The original admission script remains the target command recorded separately in the live-gates plan.
- The package preserves the existing objective and episode specification. This is still only a one-token serving diagnostic; the user-required binary-verifier GRPO K=6, compaction, and 32,768-input + 32,768-output qualification remain open.

## CPU evidence

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural4_package_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural5_budget_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural6_source_closure_v1 grpo_workstation_lab.tests.test_vllm30_v2_natural4_warmup_v1 -q`: **24 passed** in 9.729 seconds. Seven NATURAL6 tests include source-hash mutation rejection, guarded target-byte read, symlink rejection, all SHA/command bindings, and prior timeout compatibility.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural6_resident_launcher_v1.py --dry-run`: **passed**; read-only plan names the fresh NATURAL6 root and private short `/tmp/grpo-v2n6-u1000`, local QAT model, GPUs 0/1/5, PP3, rank-32 serving cap with zero adapter, and 65,536 configured total context. No live context length was exercised.
- Outer-control SHA checks of the current lease helper, monitor, launcher, live-gates plan, and admission guard each returned true. The local checkpoint full-file hash marker is reused from NATURAL4/NATURAL5 and checked against current file identity; no redundant 23-GB rehash was claimed.

## Exact-byte review anchors

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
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

Before any live lease, the independent evaluator should verify the parent uses the **guarded** admission command from the frozen plan, and that the monitor's pre/post source checks cover current bytes and fail before subprocess invocation. Root must make the value-of-information decision and reconcile actual resources, port, existing jobs, and leases.
