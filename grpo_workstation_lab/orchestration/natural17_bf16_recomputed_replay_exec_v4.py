"""Original replay executor with explicit BF16 sources and effective bounds."""

import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/adapters"))
import natural17_bf16_recomputed_replay_v4 as candidate
import qat_bf16_recomputed_replay_binding_v3 as binding
import qat_bf16_recomputed_policy_v2 as bf16
import qat_chunked_activations_policy_v1 as activations
import qat_chunked_qv_policy_v1 as projections
import gemma_tiled_efficient_training_v2 as attention
import qat_bf16_softcap_binding_v1 as softcap
import qat_bf16_softcap_logprobs_v1 as arithmetic
import natural17_chunked_replay_exec_v1 as prior
from gemma_tiled_kernel_launch_v6 import publish

subprocess = prior.subprocess
scope = dict(prior.__dict__, candidate=candidate, binding=binding,
             activations=activations, projections=projections, attention=attention)


def clone(function):
    value = FunctionType(function.__code__, scope, function.__name__, function.__defaults__, function.__closure__)
    value.__kwdefaults__ = function.__kwdefaults__
    return value


_identity = clone(prior.self_identity)
snapshot_sources = clone(prior.snapshot_sources)


def self_identity(manifest):
    result = _identity(manifest)
    uid = os.getuid()
    cgroup = f"/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{candidate.UNIT}"
    expected = {"CPUQuotaPerSecUSec": "16s", "MemoryMax": str(160 * 2**30), "MemorySwapMax": "0",
        "RuntimeMaxUSec": "15min", "TimeoutStopUSec": "1min 30s", "KillMode": "control-group",
        "Restart": "no", "NRestarts": "0", "ControlGroup": cgroup}
    shown = subprocess.run(["systemctl", "--user", "show", candidate.UNIT,
        *[f"--property={k}" for k in expected]], capture_output=True, text=True, check=True, timeout=8)
    fields = dict(line.split("=", 1) for line in shown.stdout.splitlines() if "=" in line)
    candidate.base.require(all(fields.get(k) == v for k, v in expected.items())
        and result["cgroup_text"].strip() == "0::" + cgroup, "Original effective BF16 replay bounds differ")
    state = json.loads((candidate.LAB / "orchestration/state.json").read_text())
    lease = [x for x in state["active_lab_jobs"] if x["id"] == candidate.RUN_ID]
    req = manifest["resource_request"]
    candidate.base.require(len(lease) == 1 and all(lease[0].get(k) == req[k] for k in
        ("cpu_threads", "host_ram_peak_gib_estimate", "host_ram_reserve_gib", "timeout_seconds",
         "ports", "docker_slots")), "Complete BF16 replay resource lease differs")
    group = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    quota, period = group.joinpath("cpu.max").read_text().split()
    candidate.base.require(quota != "max" and int(quota) == 16 * int(period)
        and group.joinpath("memory.max").read_text().strip() == str(160 * 2**30)
        and group.joinpath("memory.swap.max").read_text().strip() == "0"
        and group.joinpath("memory.swap.current").read_text().strip() == "0", "Effective BF16 cgroup bounds differ")
    return result


scope.update(self_identity=self_identity, snapshot_sources=snapshot_sources, write_once=publish)
def main():
    candidate.base.require(binding.softcap is softcap and softcap.arithmetic is arithmetic,
                           "Actual softcap arithmetic module binding differs")
    candidate.base.require(binding.bf16 is bf16, "Actual BF16 arithmetic binding differs")
    manifest = json.loads(candidate.MANIFEST.read_text())
    candidate.validate_for_execution(manifest)
    candidate.base.require(binding.prior.chunked_rotary is activations.chunked_rotary and
                           binding.prior.ChunkedLoRA is projections.ChunkedLoRA and
                           binding.attention is attention and binding.BACKEND == attention.NAME and
                           projections.TOKEN_CHUNK == attention.QUERY_CHUNK == 1024,
                           "Imported factory bindings differ")
    identity = self_identity(manifest)
    snapshot_sources(manifest)
    publish(candidate.OUT / "main_start.json", identity)
    code = subprocess.run(manifest["learner_command"], check=False).returncode
    publish(candidate.OUT / "main_exit.json", {**identity, "returncode": code,
            "exit_monotonic_ns": time.monotonic_ns()})
    return code


if __name__ == "__main__":
    sys.exit(main())
