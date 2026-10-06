"""CPU-only checks for the unapplied guarded train-step patch."""

import argparse
import hashlib
import importlib.util
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_train_step_32k_guard_candidate.patch")
SOURCE_SHA256 = "0c062a7035ad27db725971bbcbf6b4d4d4da8ef3d81abf47b1d6131362b3363a"


def load_candidate(directory):
    assert hashlib.sha256((ROOT / "benchmarks/resum_training.py").read_bytes()).hexdigest() == SOURCE_SHA256
    target = Path(directory) / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes((ROOT / "benchmarks/resum_training.py").read_bytes())
    subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(PATCH)], check=True)
    py_compile.compile(str(target), doraise=True)
    spec = importlib.util.spec_from_file_location("resum_training_guard_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, target


def flags(**changes):
    values = dict(fsdp_cpu_offload_first_layers=60, chunked_lora_delta=True,
                  unpinned_cpu_offload=True, trim_cache_before_backward=True,
                  rank=32, alpha=64, lora_delta_chunk_size=1024, chunk_size=128,
                  attention_backend="flex_attention", min_host_available_gib=32,
                  min_gpu_headroom_gib=1)
    values.update(changes)
    return argparse.Namespace(**values)


def main():
    with tempfile.TemporaryDirectory(prefix="resum-train-guard-test-") as directory:
        module, target = load_candidate(directory)
        assert module._validate_train_memory_flags(flags())
        assert not module._validate_train_memory_flags(flags(
            fsdp_cpu_offload_first_layers=0, chunked_lora_delta=False,
            unpinned_cpu_offload=False, trim_cache_before_backward=False))
        for changed in (dict(fsdp_cpu_offload_first_layers=24),
                        dict(chunked_lora_delta=False), dict(min_host_available_gib=31),
                        dict(min_host_available_gib=33), dict(min_gpu_headroom_gib=0.9),
                        dict(rank=16),
                        dict(attention_backend="sdpa")):
            try:
                module._validate_train_memory_flags(flags(**changed))
            except ValueError:
                pass
            else:
                raise AssertionError(f"Flag bundle accepted {changed}")

        help_text = subprocess.run([sys.executable, str(target), "train-step", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        for name in ("--fsdp-cpu-offload-first-layers", "--chunked-lora-delta",
                     "--unpinned-cpu-offload", "--trim-cache-before-backward",
                     "--min-host-available-gib", "--min-gpu-headroom-gib"):
            assert name in help_text
        assert "{0,60}" in help_text

        import torch
        import torch.distributed as dist

        def global_min(values, op):
            assert op == dist.ReduceOp.MIN
            values[0] = min(values[0].item(), 154.0)
            values[1] = min(values[1].item(), 163.0)
            values[2] = min(values[2].item(), 1.5)

        with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=160.0), \
             patch.object(module, "host_available_gib", return_value=170.0), \
             patch.object(dist, "all_reduce", side_effect=global_min):
            result = module._train_collective_memory_guard(
                "cpu", cgroup_required_gib=144, system_required_gib=160, gpu_headroom_gib=3,
                gpu_required_gib=1, stage="test")
            assert result["minimum_cgroup_headroom_gib"] == 154
            assert result["minimum_system_available_gib"] == 163
            assert result["minimum_gpu_headroom_gib"] == 1.5
            try:
                module._train_collective_memory_guard(
                    "cpu", cgroup_required_gib=155, system_required_gib=160, gpu_headroom_gib=3,
                    gpu_required_gib=1, stage="test")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Collective minimum cgroup failure was ignored")
            try:
                module._train_collective_memory_guard(
                    "cpu", cgroup_required_gib=144, system_required_gib=164, gpu_headroom_gib=3,
                    gpu_required_gib=1, stage="test")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Collective minimum system failure was ignored")
            try:
                module._train_collective_memory_guard(
                    "cpu", cgroup_required_gib=144, system_required_gib=160, gpu_headroom_gib=3,
                    gpu_required_gib=2, stage="test")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Collective minimum GPU failure was ignored")

        gib = 2**30
        with patch.object(torch.cuda, "get_device_properties",
                          return_value=SimpleNamespace(total_memory=24*gib)), \
             patch.object(torch.cuda, "max_memory_reserved", return_value=int(23.5*gib)), \
             patch.object(torch.cuda, "memory_reserved", return_value=15*gib), \
             patch.object(torch.cuda, "mem_get_info", return_value=(8*gib, 24*gib)), \
             patch.object(torch.cuda, "empty_cache"), patch.object(torch.cuda, "synchronize"):
            after_trim = module._probe_forward_gpu_headroom("cpu", trim_cache=True)
        assert 24 - after_trim["peak_reserved_gib"] == 0.5
        assert after_trim["headroom_gib"] == 8
        assert 'gpu_headroom_gib=backward["headroom_gib"]' in target.read_text()
        with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=160.0), \
             patch.object(module, "host_available_gib", return_value=170.0), \
             patch.object(dist, "all_reduce", side_effect=global_min):
            module._train_collective_memory_guard(
                "cpu", cgroup_required_gib=16, system_required_gib=32,
                gpu_headroom_gib=after_trim["headroom_gib"],
                gpu_required_gib=1, stage="post_backward")

        with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=None), \
             patch.object(module, "host_available_gib", return_value=170.0), \
             patch.object(dist, "all_reduce", side_effect=lambda values, op: None):
            try:
                module._train_collective_memory_guard(
                    "cpu", cgroup_required_gib=144, system_required_gib=160,
                    gpu_headroom_gib=3, gpu_required_gib=1, stage="pre_forward")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Unbounded cgroup was accepted")

        with patch.object(dist, "all_reduce", side_effect=lambda value, op: None):
            module._train_collective_finite_loss(torch.tensor(1.0), "cpu")
        with patch.object(dist, "all_reduce", side_effect=lambda value, op: value.zero_()):
            try:
                module._train_collective_finite_loss(torch.tensor(1.0), "cpu")
            except RuntimeError:
                pass
            else:
                raise AssertionError("Peer nonfinite loss did not stop this rank")
    print("CPU guard checks passed")


if __name__ == "__main__":
    main()
