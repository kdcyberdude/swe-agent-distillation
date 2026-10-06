# NATURAL7 parent launch-order repair: CPU candidate

**Status:** Versioned CPU candidate for independent review. This implementation did not start a GPU service, Docker task, lease, monitor, telemetry unit, or actor. NATURAL6 live artifacts are preserved.

## Observed NATURAL6 failure

`experiments/VLLM30V2NATURAL6/launch.json` reports a successful GPU service launch and its unit log saved three resident PP receipts. `parent_support_launch.json` records that monitor and telemetry were started. The monitor's terminal traceback in `monitor_unit.log` is `FileNotFoundError` for `lease_invocation.json` in `bound_launch()` before pre-attestation or an actor request. The parent had not saved the shared `lease_run.py` outer result before launching support units. This is a launch-order failure, not evidence for or against natural token generation, K=6 GRPO, or task quality.

## NATURAL7 change

- Fresh `VLLM30V2NATURAL7` manifest, controls, launcher, monitor, actor, source guard, and private artifact root keep the NATURAL6 exact local QAT checkpoint, vLLM V5, PP3 physical RTX 5090 GPUs 0/1/5, archived task #5 `fastapi_14301` one-token diagnostic, zero loaded adapter with rank-32 serving capacity, configured 65,536 total context, and 900 active + 90 stop + 10 reconciliation **estimated** reservation (3,000 RTX 5090 GPU-seconds).
- `orchestration/vllm30_v2_natural7_parent_launch_v1.py --execute` is the parent launch entry. It calls the existing shared `lease_run.py` once, preserves its create-only `launch.json`, and writes a create-only `lease_invocation.json` containing the exact lease command, stdout, stderr, and return code **before** starting monitor or telemetry. It verifies the manifest code-snapshot digest, systemd launch command, lease JSON identity, and live GPU unit invocation/PID/cgroup before support launch.
- It starts monitor and telemetry in that order using their frozen commands, records each launch and identity in `parent_support_launch.json`, checks both units remain active for roughly 1.75 seconds, and returns only when both match their exact invocation/PID/cgroup. If a support unit fails to launch or stay active, it stops only support units with matching identities and then the matching GPU service. It records cleanup results or errors. A changed/reused unit identity is rejected and never stopped by this helper. The shared lease remains subject to parent reconciliation before replacement.
- The NATURAL6 source-closure behavior is carried forward: monitor rechecks witness/admission executable SHA immediately before pre/post and while awaiting actor admission; parent admission uses the checked-byte guard from the frozen command. Previous experiment IDs and the shared lease helper were not edited.

## CPU verification

- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python -m unittest grpo_workstation_lab.tests.test_vllm30_v2_natural7_parent_launch_v1 -q`: **10 passed** in 1.903 seconds. Fake systemd tests verify receipt-before-support ordering, launch preservation, both support units active, telemetry-failure cleanup, create-only outer receipt, and refusal to stop a stale unit identity.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /usr/bin/python3 grpo_workstation_lab/orchestration/vllm30_v2_natural7_parent_launch_v1.py --dry-run`: **passed**, reporting only the resolved shared lease command and support order. No service was started.
- `PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural7_resident_launcher_v1.py --dry-run`: **passed** with NATURAL7 private root, `/tmp/grpo-v2n7-u1000`, local QAT model, GPUs 0/1/5, PP3, rank-32 serving cap, and 65,536 configured context.
- Combined NATURAL4, NATURAL5, NATURAL7, and V5 warmup regression tests: **27 passed** in 11.875 seconds. An additional combined run including NATURAL6 had **one expected historical-state failure**: NATURAL6's old `test_changed_pinned_source_fails_before_launch` asserts `server_config.json` is absent, but NATURAL6 has since been launched and that file now exists. The NATURAL7-only suite passed; no NATURAL6 file was changed to hide the result.

## Exact-byte review anchors

| File under `grpo_workstation_lab/` | SHA256 |
|---|---|
| `configs/vllm30_v2_natural7_contract_v1.json` | `371dedc8105cc74c5a5b20bd499248c01c217a68365d9c364be7bd64f1a33dc2` |
| `experiments/VLLM30V2NATURAL7/manifest.json` | `f84a359b0b998c3a5daf25390ca70ea9b26ec59cec69c7d4ced591a9ba28192c` |
| `experiments/VLLM30V2NATURAL7/actor_control_plan.json` | `0c257e152b1ab254e02fc5e0ada499560ba177ec2009a3291c21670a21d8f864` |
| `experiments/VLLM30V2NATURAL7/live_gates_plan.json` | `6ee78dd4882292c58a88df88680c98b346f55973842c87b9fc4bcd4f288011cb` |
| `experiments/VLLM30V2NATURAL7/external_controls_plan.json` | `cfc10e841f03989615b183be8afbd867d0ab77ba0f3180a9673f78dfeefd0a4b` |
| `adapters/vllm30_v2_natural7_resident_launcher_v1.py` | `4cef70cc4bee22c9541f62eefa8016b5f9bdae63ae2f4d16c34737470286d519` |
| `adapters/vllm30_v2_natural7_actor_v1.py` | `2638dc6d6c23754dd8a1deccf5732fa8db386efe0a483b52e249a2d01a43fd56` |
| `adapters/vllm30_v2_natural7_actor_admission_v1.py` | `0647c2ec3a2e2d3741f546cdd209e6d567aff3aa51f22662f35655555da08c6e` |
| `adapters/vllm30_v2_natural7_admission_guard_v1.py` | `1ce510c98bd0e3121835dbec3c9a2286e9f2996af246b6e480f75c76660dba6d` |
| `adapters/vllm30_v2_natural7_live_witness_v1.py` | `ded08a67013bf48e530ef43bcf3c99795fcce14aaa56c2ff34338b2bc8d8485a` |
| `adapters/vllm30_v2_natural7_tmp_v1.py` | `2d230038d1a297e24fe7fc42d74c9dd502546390ef200ca2a036750784401df3` |
| `orchestration/vllm30_v2_natural7_promotion_v1.py` | `4c2fb32e4d7942d53b2d0a03ae77eaa3645f52720ecc11a100235ae8d6e51fc4` |
| `orchestration/vllm30_v2_natural7_monitor_v1.py` | `fca5a48dd2c246540ae5e28a60bd388230df78395716ab3d0324bb816644bdd0` |
| `orchestration/vllm30_v2_natural7_parent_launch_v1.py` | `302e90a96718fac55706c70a25e89b2ad3a89e9aa86a3341fca9d15da0a8ef2b` |
| `tests/test_vllm30_v2_natural7_parent_launch_v1.py` | `ff8bcd0e184b89afe9e0700f1321ba409c122c0c561f8dea98ebd1bb69233a42` |

Independent review should inspect the parent helper's exact ownership checks, launch-receipt ordering, failure cleanup, and fresh model/lease admission. A successful one-token service probe would remain diagnostic; no task verifier or GRPO update has run in this package.
