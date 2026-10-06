"""CPU checks for the staged three-rank parity-only command."""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
@pytest.fixture
def candidate(tmp_path):
    target = tmp_path / "benchmarks/resum_training.py"
    target.parent.mkdir()
    target.write_bytes((ROOT / "benchmarks/resum_training.py").read_bytes())
    spec = importlib.util.spec_from_file_location("resum_parity_only_candidate", target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module, target
    sys.modules.pop(spec.name, None)


def parse(module, *extra):
    captured = []
    with patch.object(module, "parity_only_three_5090", captured.append), \
         patch.object(sys, "argv", ["resum_training.py", "parity-only-three-5090",
                                   "--rollouts", "rollouts.json", "--policy-version", "base",
                                   "--attention-backend", "sdpa", *extra]):
        module.main()
    return captured[0]


def rollouts(length=8, count=4, segments_per_rollout=1):
    segment = SimpleNamespace(input_ids=tuple(range(length)), action_mask=(False, True),
                              old_logprobs=(None, -1.), resum_segment_index=0)
    return [SimpleNamespace(task_id="task", rollout_id=str(i),
                            segments=(segment,) * segments_per_rollout)
            for i in range(count)]


def test_command_is_bounded_and_train_gate_is_unchanged(candidate):
    module, target = candidate
    args = parse(module)
    assert args.rank == 32 and args.alpha == 64 and args.chunk_size == 128
    assert args.fsdp_cpu_offload_first_layers == 60
    assert args.attention_backend == "sdpa"
    assert parse(module, "--attention-backend", "flex_attention").attention_backend == "flex_attention"
    with patch.object(sys, "argv", ["resum_training.py", "train-step", "--rollouts", "x",
                                          "--policy-version", "base", "--next-policy-version", "next",
                                          "--attention-backend", "sdpa", "--three-5090-rank-train-step"]), \
         patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "train_step", lambda parsed: module._validate_train_memory_flags(parsed)):
        # The original train-step validator still rejects SDPA under the guarded mode.
        with pytest.raises(ValueError, match="all four 32k memory controls"):
            module.main()
    assert "def _validate_train_memory_flags" in target.read_text()


@pytest.mark.parametrize("audit_error", [None, RuntimeError("drift exceeds limits")])
def test_no_optimizer_or_adapter_on_either_audit_result(candidate, tmp_path, capsys, audit_error):
    module, _ = candidate
    args = parse(module)
    args.base = tmp_path
    audit = Mock(side_effect=audit_error, return_value={"selected_tokens": 2})
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "load_rollouts", return_value=rollouts()), \
         patch.object(module, "require_base_checkpoint"), \
         patch.object(module, "host_available_gib", return_value=100), \
         patch.object(module, "_init_distributed", return_value="cpu") as init, \
         patch.object(module, "_build_distributed", return_value=(object(), None, None)) as build, \
         patch.object(module, "_probe_forward_gpu_headroom", return_value={"headroom_gib": 2}), \
         patch.object(module, "_train_collective_memory_guard") as guard, \
         patch.object(module, "audit_old_logprobs", audit), \
         patch.object(torch.distributed, "get_rank", return_value=0), \
         patch.object(torch.distributed, "destroy_process_group") as destroy:
        if audit_error:
            with pytest.raises(RuntimeError, match="drift exceeds limits"):
                module.parity_only_three_5090(args)
        else:
            module.parity_only_three_5090(args)
            assert json.loads(capsys.readouterr().out)["event"] == "parity_only_summary"
        init.assert_called_once_with(three_5090_rank_diagnostic=True)
        build.assert_called_once_with(args, with_optimizer=False)
        guard.assert_called_once()
        audit.assert_called_once()
        destroy.assert_called_once()


@pytest.mark.parametrize("change,error", [({"rank": 16}, "rank32"),
                                         ({"policy_version": "next"}, "base-policy"),
                                         ({"parity_mean_tolerance": float("nan")}, "finite")])
def test_rejects_invalid_configuration_before_gpu(candidate, change, error):
    module, _ = candidate
    args = parse(module)
    for key, value in change.items():
        setattr(args, key, value)
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "_init_distributed") as init:
        with pytest.raises(ValueError, match=error):
            module.parity_only_three_5090(args)
        init.assert_not_called()


def test_rejects_large_input_before_gpu(candidate):
    module, _ = candidate
    args = parse(module)
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "load_rollouts", return_value=rollouts(32769)), \
         patch.object(module, "_init_distributed") as init:
        with pytest.raises(ValueError, match="32768"):
            module.parity_only_three_5090(args)
        init.assert_not_called()
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "load_rollouts", return_value=rollouts(8, segments_per_rollout=65)), \
         patch.object(module, "_init_distributed") as init:
        with pytest.raises(ValueError, match="256 segments"):
            module.parity_only_three_5090(args)
        init.assert_not_called()


def test_accepts_192_segments_and_reserves_memory_for_long_sdpa(candidate):
    module, _ = candidate
    args = parse(module)
    group = rollouts(length=24576, segments_per_rollout=48)
    assert sum(len(rollout.segments) for rollout in group) == 192
    with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,5"}), \
         patch.object(module, "load_rollouts", return_value=group), \
         patch.object(module, "require_base_checkpoint"), \
         patch.object(module, "host_available_gib", return_value=100), \
         patch.object(module, "_init_distributed", return_value="cpu"), \
         patch.object(module, "_build_distributed", return_value=(object(), None, None)), \
         patch.object(module, "_probe_forward_gpu_headroom", return_value={"headroom_gib": 9}), \
         patch.object(module, "_train_collective_memory_guard") as guard, \
         patch.object(module, "audit_old_logprobs", return_value={}), \
         patch.object(torch.distributed, "get_rank", return_value=0), \
         patch.object(torch.distributed, "destroy_process_group"):
        module.parity_only_three_5090(args)
        assert guard.call_args.kwargs["gpu_required_gib"] == 8
        assert guard.call_args.kwargs["cgroup_required_gib"] == 80
        assert guard.call_args.kwargs["system_required_gib"] == 96
