"""Check profiler coexistence, range closure and continued exact toy work."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import torch

import deep_profile_runtime as profiling
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resum_training import Segment


def copy_dense_operand(weight, device):
    return weight.to(device=device, non_blocking=False)


# Exercise the selected-function callback without changing any actual adapter.
copy_dense_operand.__code__ = copy_dense_operand.__code__.replace(
    co_filename=str(Path(__file__).resolve().parents[2] / "grpo_workstation_lab/adapters/deep_smoke.py"))


class Runtime:
    def backward(self, policy, rollout, segment, advantage, device):
        self.rounds += 1
        shared_native_forward(self.inputs, {"stem": "model.language_model.layers.0.mlp.gate_proj"}, None)
        return self.rounds


def shared_native_forward(inputs, spec, prepared_provider):
    weight = copy_dense_operand(torch.ones((16, 16)), inputs.device)
    (inputs @ weight).sum().backward()


shared_native_forward.__code__ = shared_native_forward.__code__.replace(
    co_filename=str(Path(__file__).resolve().parents[2] / "grpo_workstation_lab/adapters/deep_smoke.py"))


def main():
    output = Path(sys.argv[1]).resolve()
    (output / "deep-profile").mkdir()
    profiling.install(SimpleNamespace(CurrentRuntime=Runtime))
    runtime = Runtime()
    runtime.rounds = 0
    runtime.namespace = {"torch": torch}
    runtime.manifest = {"resource_request": {"artifact_root": str(output)}}
    runtime.inputs = torch.ones((16, 16), device="cuda:0", requires_grad=True)
    for round_id in range(1, 5):
        assert runtime.backward(None, None, Segment((1, 2), (False, True), (None, 0.0)), None,
                                torch.device("cuda:0")) == round_id
    torch.cuda.synchronize()
    assert torch.equal(runtime.inputs.grad, torch.full_like(runtime.inputs, 64))
    assert sys.getprofile() is None
    receipt = json.loads((output / "deep-profile/capture-rank0.json").read_text())
    assert [item["round"] for item in receipt["rounds"]] == [2, 3]
    assert receipt["selected_python_calls"]["copy_dense_operand"] == 2
    assert receipt["cpu_trace_scope"].startswith("One first shared_native_forward MLP call")
    (output / "smoke-result.json").open("x").write(json.dumps({
        "status": "pass", "rounds_completed": 4, "exact_gradient": True,
        "profiled_rounds": [2, 3], "last_round_after_profile_stop": True,
        "cuda_version": torch.version.cuda, "pid": os.getpid(), "uid": os.getuid()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
