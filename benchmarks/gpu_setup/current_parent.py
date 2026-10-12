"""Fresh benchmark namespace for the qualified CURRENT parent; numeric code unchanged.

The inherited CLI defaults to a CPU dry run. Use explicit original P4/group5
inputs and a create-only RESUMNATIVEK6UPDATEGPUSETUP... identity. The original
source, preparation, resource, admission and exact-gradient gates still apply.
"""
import io
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/orchestration"),
               str(ROOT / "grpo_workstation_lab/adapters")]
import launch_native_CURRENT_shared_MLP_stream_cycle_parent_v6 as parent


def main():
    identity = None
    for flag in ("--id", "--release-worker", "--build-packed"):
        if flag in sys.argv:
            value = sys.argv[sys.argv.index(flag) + 1]
            identity = value if flag == "--id" else Path(value).name if flag == "--release-worker" else Path(value).parent.name
            break
    if "--cpu-ready" in sys.argv:
        raw = sys.stdin.read()
        spec = json.loads(raw)
        identity = Path(spec["output"]).parent.name
        sys.stdin = io.StringIO(raw)
    if not identity or not re.fullmatch(r"RESUMNATIVEK6UPDATEGPUSETUP[A-Z0-9]+", identity):
        raise ValueError("Supply a fresh --id RESUMNATIVEK6UPDATEGPUSETUP... benchmark identity")
    import boot_evidence
    boot_evidence.bind(parent.gate)
    # Functions inherited through the V1..V6 wrappers retain their module
    # globals. Apply this namespace-only delta consistently to every wrapper.
    for name, module in list(sys.modules.items()):
        if name.startswith("launch_native_CURRENT_shared_MLP_stream_cycle_parent_v"):
            module.IDENTITIES = {"candidate": (identity, 29838)}
            module.__file__ = __file__
    qualified_build = parent.build

    def benchmark_build(args):
        manifest, ready = qualified_build(args)
        if manifest is not None:
            path = Path(boot_evidence.__file__)
            manifest["source_sha256"][str(path.relative_to(ROOT))] = parent.p.sha(path)
            if boot_evidence.PLAN.exists():
                path = boot_evidence.PLAN
                manifest["shared_backing_plan"] = {"path": str(path), "sha256": parent.p.sha(path)}
                manifest["source_sha256"][str(path.relative_to(ROOT))] = parent.p.sha(path)
            path = Path(__file__).with_name("replay_worker.py")
            original_worker = str(ROOT / "grpo_workstation_lab/adapters/native_CURRENT_shared_MLP_stream_update_v2.py")
            for name in ("command", "coordinator_command"):
                command = manifest[name]
                index = command.index(original_worker)
                command[index:index + 1] = [str(path), "current"]
            manifest["source_sha256"][str(path.relative_to(ROOT))] = parent.p.sha(path)
            disable = os.environ.get("GPU_SETUP_NCCL_P2P_DISABLE", "0")
            if disable not in ("0", "1"):
                raise ValueError("Invalid benchmark P2P control")
            command = manifest["command"]
            boundary = command.index("/usr/bin/python3")
            command[boundary:boundary] = ["NCCL_DEBUG=INFO", "NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM",
                                          "NCCL_P2P_DISABLE=" + disable]
        return manifest, ready

    parent.build = benchmark_build
    parent.main()


if __name__ == "__main__":
    main()
