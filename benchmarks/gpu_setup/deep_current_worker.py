"""Launch one Nsight child inside the original coordinator's owned cgroup."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
NSYS = Path("/home/kd/.local/opt/nvidia/nsight-systems/2026.3.2/bin/nsys")
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/orchestration"),
               str(ROOT / "grpo_workstation_lab/adapters")]


def main():
    manifest_path = Path(sys.argv[sys.argv.index("--runtime-manifest") + 1])
    manifest = json.loads(manifest_path.read_text())
    identity = manifest["id"]
    if not re.fullmatch(r"RESUMNATIVEK6UPDATEGPUSETUP[A-Z0-9]+", identity) or manifest_path.parent.name != identity:
        raise ValueError("Only a fresh GPUSETUP diagnostic manifest is accepted")
    import PP1_three_actor_K6_gate_v1 as model_gate
    import boot_evidence
    boot_evidence.bind(model_gate)
    import native_CURRENT_eight_async_gate_v1 as gate
    gate.IDENT = identity
    gate.before_torch()
    gate.source_gate(manifest)
    if "--inside-nsys" not in sys.argv:
        rank = int(os.environ["RANK"])
        output = manifest_path.parent / "deep-profile"
        output.mkdir(exist_ok=True)
        argv = [str(NSYS), "profile", "--trace=cuda,nvtx,osrt", "--sample=none", "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--kill=none",
                "--cuda-trace-scope=process-tree", "--cudabacktrace=memory:1000000,sync:1000000",
                "--osrt-threshold=100000", "--export=sqlite", "--force-overwrite=false",
                "--output=" + str(output / f"rank{rank}"),
                sys.executable, str(Path(__file__).resolve()), "--inside-nsys", *sys.argv[1:]]
        receipt = {"rank": rank, "launcher_pid": os.getpid(), "invocation_id": os.environ["INVOCATION_ID"],
                   "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(), "command": argv,
                   "nsys_sha256": hashlib.sha256(NSYS.read_bytes()).hexdigest(), "uid": os.getuid(),
                   "full_24_round_worker_retained": True}
        (output / f"launch-rank{rank}.json").open("x").write(json.dumps(receipt, indent=2) + "\n")
        os.execv(str(NSYS), argv)
    sys.argv.remove("--inside-nsys")
    import native_CURRENT_eight_async_runtime_v1 as runtime
    import deep_profile_runtime
    deep_profile_runtime.install(runtime)
    # The original worker repeats its before-Torch admission, then owns all math.
    import native_CURRENT_eight_async_update_v1 as worker
    worker.main()


if __name__ == "__main__":
    main()
