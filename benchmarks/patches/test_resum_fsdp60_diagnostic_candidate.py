"""CPU-only contract checks for the unapplied 60-layer diagnostic patch."""

import importlib.util
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_fsdp60_diagnostic_candidate.patch")


def main():
    with tempfile.TemporaryDirectory(prefix="resum-fsdp60-test-") as directory:
        target = Path(directory) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        target.write_bytes((ROOT / "benchmarks/resum_training.py").read_bytes())
        subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(PATCH)], check=True)
        py_compile.compile(str(target), doraise=True)
        spec = importlib.util.spec_from_file_location("resum_fsdp60_candidate", target)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        help_text = subprocess.run([sys.executable, str(target), "probe", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        assert "{0,24,48,60}" in help_text
        source = target.read_text()
        assert "if args.fsdp_cpu_offload_first_layers in (48, 60):" in source
        assert "activation_allowance = 128 if lengths == (32768,) else 32" in source
        assert "min_cgroup_gib=activation_allowance + 16" in source
        assert "min_system_gib=args.min_host_available_gib + activation_allowance" in source
        assert "min_cgroup_gib=16" in source
        assert "min_system_gib=args.min_host_available_gib" in source

        import torch.distributed as dist

        def vote(cgroup, system, gpu, *, cgroup_required, system_required, stage,
                 peer_cgroup=None):
            def reduce(values, op):
                assert op == dist.ReduceOp.MIN
                if peer_cgroup is not None:
                    values[0] = min(values[0].item(), peer_cgroup)

            with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=cgroup), \
                 patch.object(module, "host_available_gib", return_value=system), \
                 patch.object(dist, "all_reduce", side_effect=reduce), \
                 patch.object(dist, "get_rank", return_value=0):
                return module._diagnostic_collective_memory_guard(
                    "cpu", min_cgroup_gib=cgroup_required, min_system_gib=system_required,
                    gpu_headroom_gib=gpu, stage=stage, offloaded_layers=60)

        forward = dict(cgroup_required=144, system_required=160, stage="pre_forward")
        assert vote(154, 163, float("inf"), **forward)["event"] == "fsdp60_host_guard"
        backward = dict(cgroup_required=16, system_required=32, stage="pre_backward")
        assert vote(38.23, 49.68, 15.38, **backward)["minimum_cgroup_headroom_gib"] == 38.23
        for cgroup, system, gpu, limits, peer in (
            (143.9, 163, float("inf"), forward, None),
            (154, 159.9, float("inf"), forward, None),
            (None, 163, float("inf"), forward, None),
            (38.23, 31.9, 15.38, backward, None),
            (38.23, 49.68, 0.9, backward, None),
            (38.23, 49.68, 15.38, backward, 15.9),
        ):
            try:
                vote(cgroup, system, gpu, **limits, peer_cgroup=peer)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"Guard accepted unsafe margins: {cgroup}, {system}, {gpu}")
    print("60-layer diagnostic CPU checks passed")


if __name__ == "__main__":
    main()
