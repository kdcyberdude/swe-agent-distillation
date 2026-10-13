"""CPU algebra/contract checks; no compiled Mirage numerical qualification."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf.mirage_e2b import (
    baseline_bound, build_lora_decode_graph, run_lora_decode,
)


class AlgebraGraph:
    """Evaluate the graph's specified operations using supplied FP64 operands."""
    def __init__(self, inputs):
        self.inputs = iter(inputs)

    def new_input(self, dims, dtype, strides=None):
        tensor = next(self.inputs)
        assert tuple(tensor.shape) == dims
        if strides is not None:
            assert tensor.stride() == strides
        return tensor

    matmul = staticmethod(torch.matmul)
    add = staticmethod(torch.add)
    mul = staticmethod(torch.mul)

    def mark_output(self, tensor):
        self.output = tensor


@pytest.mark.parametrize("scale", [0.0, 0.5, 2.0])
def test_rank32_graph_transposes_and_scale(scale):
    gen = torch.Generator().manual_seed(3407)
    x, w, a, b = [torch.randn(shape, generator=gen, dtype=torch.float64)
                   for shape in [(1, 48), (64, 48), (32, 48), (64, 32)]]
    graph = AlgebraGraph([x, w.t(), a.t(), b.t(), torch.tensor([[scale]])])
    mi = SimpleNamespace(new_kernel_graph=lambda: graph, bfloat16=object())
    build_lora_decode_graph(mi, 48, 64)
    expected = torch.nn.functional.linear(x, w)
    expected += scale * torch.nn.functional.linear(torch.nn.functional.linear(x, a), b)
    torch.testing.assert_close(graph.output, expected, rtol=1e-12, atol=1e-12)


def operands():
    return [torch.zeros(shape, dtype=torch.bfloat16)
            for shape in [(1, 1, 48), (64, 48), (32, 48), (64, 32), (1, 1)]]


def never_called(**kwargs):
    raise AssertionError("Invalid inputs must not reach the compiled kernel")


def test_rejects_training_before_dispatch():
    with torch.enable_grad(), pytest.raises(RuntimeError, match="inference-only"):
        run_lora_decode(never_called, *operands())


@pytest.mark.parametrize("index, replacement, message", [
    (0, (1, 2, 48), "one-token"),
    (2, (16, 48), "rank32"),
    (3, (64, 16), "rank32"),
    (4, (2, 1), "scale"),
])
def test_rejects_contract_changes(index, replacement, message):
    inputs = operands()
    inputs[index] = torch.zeros(replacement, dtype=torch.bfloat16)
    with torch.no_grad(), pytest.raises(ValueError, match=message):
        run_lora_decode(never_called, *inputs)


def test_does_not_silently_cast_or_run_on_cpu():
    inputs = operands()
    inputs[2] = inputs[2].float()
    with torch.no_grad(), pytest.raises(ValueError, match="BF16"):
        run_lora_decode(never_called, *inputs)
    with torch.no_grad(), pytest.raises(ValueError, match="CUDA"):
        run_lora_decode(never_called, *operands())


def test_speedup_bound_uses_complete_training_time():
    bound = baseline_bound({"generation": [{"host_call_seconds": 20},
                                           {"host_call_seconds": 10}],
                            "training_wall_seconds": 100})
    assert bound["generation_fraction"] == pytest.approx(0.3)
    assert bound["whole_cycle_speedup_if_generation_2x"] == pytest.approx(1 / 0.85)
    with pytest.raises(ValueError):
        baseline_bound({"generation": [{"host_call_seconds": 100}],
                        "training_wall_seconds": 100})
