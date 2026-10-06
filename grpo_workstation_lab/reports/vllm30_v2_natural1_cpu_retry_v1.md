# VLLM30V2NATURAL1: bounded ZeroMQ socket-path retry

## Observed trigger

`VLLM30V2NATURAL0/unit.log` recorded `zmq.error.ZMQError`: its
`ipc:///home/kd/.../experiments/VLLM30V2NATURAL0/tmp/<UUID>` pathname was
longer than Linux `sockaddr_un.sun_path`'s 107-character limit. NATURAL0
stopped before GPU workers or resident receipts. Parent telemetry found the
three selected GPUs at their baseline memory levels. These are observations
from NATURAL0, not NATURAL1 results.

## Controlled retry

NATURAL1 preserves the same local QAT checkpoint, vLLM 0.30 staged V2
worker/native tap, PP3 GPUs 0/1/5, rank-32 LoRA capacity with no adapter
loaded, one natural task-#5 token, 65,536 configured model length, one actor,
900-second server and 360-second actor bounds. The changed factor is a short
private ZeroMQ base path. The new launcher explicitly sets both `TMPDIR` and
`VLLM_RPC_BASE_PATH` to `/tmp/grpo-v2n1-u<uid>`. The helper requires
`len(path_bytes) + 1 + 64 <= 107`, leaving room beyond vLLM's observed
36-character UUID socket basename. The launcher pins the installed vLLM
`network_utils.py` and `envs.py` source bytes for this behavior. vLLM 0.30's
`vllm/utils/network_utils.py:get_open_zmq_ipc_path` reads
`envs.VLLM_RPC_BASE_PATH` and appends `/` plus a UUID. This source finding
motivates the change; a live startup pass remains unobserved.

The launcher creates that exact path exclusively as 0700 and writes a 0600
marker recording experiment ID, unit, UID, directory device/inode, and
InvocationID. An existing path or symlink fails closed. The separate
`vllm30_v2_natural1_tmp_v1.py --cleanup` command checks exact path, marker,
owner, mode, inode, inactive unit, zero MainPID, and empty owned cgroup before
removing only that directory. A deactivating unit is treated as busy.
The parent must first reconcile and stop the exact owned unit; cleanup is not
automatic after `execve`. If creation succeeds but startup fails, this
cleanup is a required post-stop action before any retry.

NATURAL1 uses a fresh private experiment root, manifest, contract, actor
plan, external controls, live-gates plan, launcher, actor, resident/HTTP
attestor, actor admission gate, and exact-unit monitor. The prior 23-GB
full-file hash receipt was copied byte-for-byte into the new root and remains
bound to the current model file device/inode/size/mtime at launcher and
witness admission. NATURAL1 did not rehash the model; the receipt is explicitly
a prior hash plus current file identity check. NATURAL0 source and results
remain immutable.

## CPU evidence and launch boundary

`python -m pytest -q grpo_workstation_lab/tests/test_vllm30_v2_natural1_cpu_v1.py`
gave **5 passed**. Tests cover source-pinned launcher dry plan, both short
environment paths and configured context/rank, exclusive private temp
creation and marker-bound cleanup, refusal to clean an active unit, symlink
and oversized pathname rejection, deactivating-unit refusal, and NATURAL1
actor-plan/preflight pins.
`benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural1_resident_launcher_v1.py --dry-run`
also exited zero without creating the short temp path. No GPU, Docker, or
systemd operation was performed by this implementation agent.

Parent-owned launch sequence after independent review and fresh lease:

1. Start the existing bounded lease runner on
   `experiments/VLLM30V2NATURAL1/manifest.json`; its command starts the
   NATURAL1 launcher in `grpo-lab-vllm30v2natural1.service` under the
   frozen `external_controls_plan.json`.
2. Run the new NATURAL1 monitor/telemetry controls, then the `pre_command`
   and `actor_admission_command` in `live_gates_plan.json`. Admit exactly
   one actor under `actor_control_plan.json` only after those pass.
3. Run `post_command` while the same service remains live; save receipts,
   stop/reconcile only the owned unit, then run
   `benchmarks/.venv/bin/python grpo_workstation_lab/adapters/vllm30_v2_natural1_tmp_v1.py --cleanup`.

The source SHA registry is in the parent-facing implementation handoff and
in the pinned plans. This diagnostic does not qualify a real K=6 GRPO group,
optimizer update, compaction, or the 32,768-input plus 32,768-output case.
