# Independent prelaunch review: VLLM30V2NATURAL1

**Verdict: conditional CPU PASS for one bounded startup retry. No service, GPU load, Docker environment, actor call, or model result has been observed.** The retry changes the ZeroMQ socket base path that caused NATURAL0 to fail before model load. Parent-only launch remains gated by a fresh lease and the frozen live checks below.

## Exact reviewed bytes

| Artifact | SHA256 |
|---|---|
| `adapters/vllm30_v2_natural1_tmp_v1.py` | `48c15e1b8f3a68f27c1b034c5798c3b2e4e88931ee79586f6d4c9b44a131b590` |
| `adapters/vllm30_v2_natural1_resident_launcher_v1.py` | `78ea59a03901c24b787179752af47b4e9d8cad4024117045cd85f8849b1f16a9` |
| `adapters/vllm30_v2_natural1_actor_v1.py` | `9308edf062dc304e0d772d6c8965b9932a5ca099c8b64e9832107530b1c80aeb` |
| `adapters/vllm30_v2_natural1_live_witness_v1.py` | `2d8138e825297281774b684626951399c004e43c9cea0906c521d23748f22be8` |
| `adapters/vllm30_v2_natural1_actor_admission_v1.py` | `a65100c72da3d5c18f026436025f329743d309f40c019ed750756b6b5e591117` |
| `orchestration/vllm30_v2_natural1_monitor_v1.py` | `dc3c32c2bbd68b1670651d5844d5fe723645aff175b9f2db3926084d0b3de449` |
| `tests/test_vllm30_v2_natural1_cpu_v1.py` | `823e01c48578d7d349941851928006a27379374af03838fb3ea81e66fe5c1a52` |
| `experiments/VLLM30V2NATURAL1/manifest.json` | `541bbc2c6350737fb2a6f72f6050df9f05c0ba0687da64d440e9453a879cad79` |
| `experiments/VLLM30V2NATURAL1/external_controls_plan.json` | `52053d720502b8e5746fb10e86ad5d99e2b085afdca44fecbd0a863b01460b28` |
| `experiments/VLLM30V2NATURAL1/actor_control_plan.json` | `9f7e19a0a07234a7583e33b68567a9ba116a8f4eaba6d20ef7e68d49d292bd88` |
| `experiments/VLLM30V2NATURAL1/live_gates_plan.json` | `12fbf8826af79f018237c0543b253fd4d8e347ac924af4f0c3e8acad2dd89d8d` |

The new actor, witness, admission and monitor differ from their reviewed NATURAL0 versions only in experiment identity, paths, imports and actor-plan SHA. The launcher additionally pins the short-temp helper and the installed vLLM `network_utils.py` (`383648e9374a6f2304fec91bd6a54aeb0301c009e69c267bcdc4dfbed38e20e9`) and `envs.py` (`fbd370b2f56ff798d373e85705c9e044ccae893ef974f2800eec4ef6f2b4fb7f`) source bytes. A read-only cross-pin script independently checked 14 relationships, all true: source/manifest/actor/preflight/monitor hashes, witness/admission actor-plan bindings, frozen commands, both temp environment variables, exact cleanup command, experiment ID, path bound and absent fresh temp path. The 23-GB weight hash was **not** repeated; the copied 0600 preflight receipt was hash checked and tied to current model file device/inode/size/mtime by `launcher.plan()`.

## Socket-path and cleanup evidence

Installed vLLM 0.30.0 `vllm/utils/network_utils.py:get_open_zmq_ipc_path` uses `envs.VLLM_RPC_BASE_PATH` plus a UUID. The NATURAL1 launcher explicitly sets both `TMPDIR` and `VLLM_RPC_BASE_PATH` to `/tmp/grpo-v2n1-u1000`. Its preflight computes an 85-byte maximum candidate path against the 107-byte limit; the NATURAL0 observed path exceeded that limit. The helper rejects an existing path or symlink, exclusively creates a 0700 directory and a 0600 marker bound to unit, UID, device/inode and invocation. The final cleanup helper refuses active, activating, deactivating, unknown or nonzero-MainPID unit states; it also checks nested cgroup processes when systemd reports a cgroup and requires safe `shutil.rmtree` support. The parent should confirm a terminal exact unit and drained owned cgroup before calling cleanup; a terminal `ControlGroup=` may be empty, so the helper alone is not a complete independent orphan-process audit.

## CPU commands and launch conditions

- `python3 -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_natural1_cpu_v1.py grpo_workstation_lab/tests/test_vllm30_v2_natural_live_witness_v1.py` → **15 passed**. The five NATURAL1 tests include short-path/pin preflight, private create/cleanup, symlink/long-path refusal, deactivating-unit refusal, and fresh actor-plan/preflight bindings. The 10 inherited witness tests cover three-rank and native/HTTP join faults.
- `benchmarks/.venv/bin/python -m unittest discover -s grpo_workstation_lab/tests -p test_vllm30_v2_natural_actor_admission_v1.py -q` → **7 passed** for the inherited admission logic.
- `benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural1_resident_launcher_v1.py --dry-run >/dev/null` → exit 0; no runtime temp directory was created.

Before a live call, the parent must reconcile existing work, acquire the exact PP3 5090 lease, enforce the frozen 900-second systemd bound and monitor/telemetry, then require three live resident/zero-adapter PP witnesses and fresh actor admission at server elapsed time no more than 500 seconds. The exact actor is one request with a 360-second bound and no retry. A pass additionally requires the post witness to join all three request receipts, the one selected worker token/raw score, native terminal and HTTP response; cleanup must target only the owned unit and marker-bound temp directory. Any missing receipt or changed source is a failed gate. Configured 65,536 model length and rank-32 LoRA capacity do not qualify the 32,768-input plus 32,768-output case, an adapter update, a K=6 episode, compaction or task quality.
