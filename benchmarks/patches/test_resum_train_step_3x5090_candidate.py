"""CPU-only checks for the unapplied three-rank train-step candidate."""

import argparse
import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_train_step_3x5090_candidate.patch")
SOURCE_SHA256 = "d48dadefa4b9745bf7b4d605e3be1d7e046d48fcbd562dd6aeb00392adedc5dd"


def load_candidate(directory):
    source = ROOT / "benchmarks/resum_training.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SOURCE_SHA256
    target = Path(directory) / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "-p1", "-d", directory, "-i", str(PATCH)], check=True)
    spec = importlib.util.spec_from_file_location("resum_training_3x5090_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, target


def flags(**changes):
    values = dict(three_5090_rank_train_step=True, fsdp_cpu_offload_first_layers=60,
                  chunked_lora_delta=True, unpinned_cpu_offload=True,
                  trim_cache_before_backward=True, rank=32, alpha=64,
                  lora_delta_chunk_size=1024, chunk_size=128,
                  attention_backend="flex_attention", min_host_available_gib=32,
                  min_gpu_headroom_gib=1)
    values.update(changes)
    return argparse.Namespace(**values)


def check_rejected(call):
    try:
        call()
    except (ValueError, RuntimeError):
        return
    raise AssertionError("Invalid guarded train-step configuration was accepted")


def main():
    with tempfile.TemporaryDirectory(prefix="resum-train-3x5090-") as directory:
        module, target = load_candidate(directory)
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}):
            assert module._validate_train_memory_flags(flags())
            assert not module._validate_train_memory_flags(flags(
                three_5090_rank_train_step=False, fsdp_cpu_offload_first_layers=0,
                chunked_lora_delta=False, unpinned_cpu_offload=False,
                trim_cache_before_backward=False))
            for change in (dict(three_5090_rank_train_step=False),
                           dict(fsdp_cpu_offload_first_layers=24),
                           dict(chunked_lora_delta=False), dict(rank=16),
                           dict(attention_backend="sdpa"),
                           dict(min_gpu_headroom_gib=0.5)):
                check_rejected(lambda: module._validate_train_memory_flags(flags(**change)))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2"}):
            check_rejected(lambda: module._validate_train_memory_flags(flags()))

        import torch
        import torch.distributed as dist

        def global_min(values, op):
            assert op == dist.ReduceOp.MIN
            values[:] = torch.minimum(values, torch.tensor([81., 97., 1.2]))

        with patch.object(module, "_diagnostic_cgroup_headroom_gib", return_value=90.), \
             patch.object(module, "host_available_gib", return_value=105.), \
             patch.object(dist, "all_reduce", side_effect=global_min):
            result = module._train_collective_memory_guard(
                "cpu", cgroup_required_gib=80, system_required_gib=96,
                gpu_headroom_gib=2., gpu_required_gib=1., stage="pre_forward")
            assert result["minimum_cgroup_headroom_gib"] == 81.
            assert result["minimum_system_available_gib"] == 97.
            for limits in ((82, 96, 1), (80, 98, 1), (80, 96, 1.3)):
                check_rejected(lambda: module._train_collective_memory_guard(
                    "cpu", cgroup_required_gib=limits[0],
                    system_required_gib=limits[1], gpu_headroom_gib=2.,
                    gpu_required_gib=limits[2], stage="pre_forward"))
        with patch.object(dist, "all_reduce", side_effect=lambda value, op: value.zero_()):
            check_rejected(lambda: module._train_collective_finite_loss(
                torch.tensor(1.), "cpu"))

        text = target.read_text()
        assert "_init_distributed(three_5090_rank_train_step=guarded_memory)" in text
        assert "cgroup_required_gib=80, system_required_gib=96" in text
        assert text.count("cgroup_required_gib=16, system_required_gib=32") == 2
        assert '"world_size": dist.get_world_size()' in text
        help_text = subprocess.run([sys.executable, str(target), "train-step", "--help"],
                                   check=True, capture_output=True, text=True).stdout
        assert "--three-5090-rank-train-step" in help_text
    print("Three-rank CPU guard checks passed")


if __name__ == "__main__":
    main()
