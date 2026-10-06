"""CPU-only contract checks for the unapplied 48-layer FSDP diagnostic patch."""

import importlib.util
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_fsdp48_diagnostic_candidate.patch")


def main():
    with tempfile.TemporaryDirectory(prefix="resum-fsdp48-test-") as directory:
        target = Path(directory) / "benchmarks/resum_training.py"
        target.parent.mkdir()
        target.write_bytes((ROOT / "benchmarks/resum_training.py").read_bytes())
        subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(PATCH)], check=True)
        py_compile.compile(str(target), doraise=True)
        spec = importlib.util.spec_from_file_location("resum_fsdp48_candidate", target)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)

        help_text = subprocess.run([sys.executable, str(target), "probe", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        assert "{0,24,48}" in help_text
        source = target.read_text()
        assert "if index < cpu_offload_first_layers" in source
        assert "activation_allowance = 128 if lengths == (32768,) else 32" in source
        assert "min_cgroup_gib=activation_allowance + 16" in source
        assert "min_cgroup_gib=16" in source

        import torch.distributed as dist

        def vote(cgroup, system, gpu=5):
            with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=cgroup), \
                 patch.object(module, "host_available_gib", return_value=system), \
                 patch.object(dist, "all_reduce", side_effect=lambda values, op: None), \
                 patch.object(dist, "get_rank", return_value=0):
                return module._diagnostic_collective_memory_guard(
                    "cpu", min_cgroup_gib=16, min_system_gib=32,
                    gpu_headroom_gib=gpu, stage="pre_backward")

        assert vote(29.1, 48.4)["minimum_cgroup_headroom_gib"] == 29.1
        for values in ((13.1, 48.4, 5), (29.1, 31.9, 5), (29.1, 48.4, 0.9),
                       (None, 48.4, 5)):
            try:
                vote(*values)
            except RuntimeError:
                pass
            else:
                raise AssertionError(f"Guard accepted unsafe margins: {values}")

        def peer_min(values, op):
            assert op == dist.ReduceOp.MIN
            values[0] = 13.1

        with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=29.1), \
             patch.object(module, "host_available_gib", return_value=48.4), \
             patch.object(dist, "all_reduce", side_effect=peer_min), \
             patch.object(dist, "get_rank", return_value=0):
            try:
                module._diagnostic_collective_memory_guard(
                    "cpu", min_cgroup_gib=16, min_system_gib=32,
                    gpu_headroom_gib=5, stage="pre_backward")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Peer cgroup failure did not abort this rank")
    print("48-layer diagnostic CPU checks passed")


if __name__ == "__main__":
    main()
