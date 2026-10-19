"""Support offset, checkpointed fixed-KV dependency, and observer restoration."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_late_support as candidate
import small_sft_late_support_run as worker


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Sequential(torch.nn.Linear(4, 8, bias=False), torch.nn.Tanh(),
                                       torch.nn.Linear(8, 4, bias=False)).double()

    def forward(self, x, k, v):
        h = x + torch.softmax(x@k.transpose(-1, -2), -1)@v*.01
        return h + self.mlp(h)*.01


@pytest.mark.parametrize('checkpointed', [False, True])
def test_full_coordinate_support_preserves_native_gradients_and_retires(checkpointed):
    torch.manual_seed(942)
    layers = [Layer() for _ in range(20)]
    values = torch.randn(1, 7, 4, dtype=torch.float64)
    monitor = candidate.Monitor(torch, dict(input_ids=[0]*7, loss_start=4))

    def run(observe):
        root = values.clone().requires_grad_()
        # Early K/V generation makes root gradients dense, unlike late inputs.
        k, v = root*1.2, root*.7
        x = root+.1
        if observe:
            monitor.watch(14, 'input', root)
            for i, layer in enumerate(layers, 15):
                monitor.attach(layer, i)
        for layer in layers:
            x = checkpoint(layer, x, k, v, use_reentrant=False) if checkpointed else layer(x, k, v)
        x[:, 3:6].square().sum().backward()
        return root.grad, [p.grad.clone() for layer in layers for p in layer.parameters()]

    baseline, parameters = run(False)
    for layer in layers:
        layer.zero_grad(set_to_none=True)
    observed, observed_parameters = run(True)
    assert torch.equal(baseline, observed)
    assert all(torch.equal(a, b) for a, b in zip(parameters, observed_parameters))
    report = monitor.receipt()
    assert report['passed'] and report['hooks_retired'] and report['hidden_support'] == [3, 6]
    assert report['records']['14.input']['inactive_nonzeros'] > 0
    assert all(not module._forward_hooks and not module._forward_pre_hooks
               for layer in layers for module in layer.modules())


def test_offset_rejects_empty_or_invalid_target_range():
    for start in (0, 7):
        with pytest.raises(AssertionError):
            candidate.support_bounds(dict(input_ids=[0]*7, loss_start=start))


def test_native_worker_recipe_and_failure_restoration(tmp_path):
    for name in ('small_sft_late_support_cpu.py', 'small_sft_late_support_probe.py'):
        path = Path(worker.__file__).with_name(name)
        compile(path.read_text(), name, 'exec')
    source = Path(worker.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    rewritten = worker.rewrite(source)
    compile(rewritten, 'support-worker', 'exec')
    assert rewritten.count('support.binding(') == 1
    assert 'observe=False' in rewritten and 'small_sft_compressed_mlp_scratch_binding as compressed' in rewritten
    assert '_residual_scope(residual_rms,torch,gemma)' in rewritten
    original = Layer.__init__
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.binding(torch, SimpleNamespace(Gemma4TextDecoderLayer=Layer), output=tmp_path,
                               rank=2, example=dict(input_ids=[0]*7, loss_start=4)):
            raise RuntimeError('partial')
    assert Layer.__init__ is original
    report = json.loads((tmp_path/'rank2.late-support.json').read_text())
    assert report['restored'] and not report['complete'] and not report['passed']
