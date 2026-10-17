import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from benchmarks.training_perf import large_sft_saved_global as saved


def test_exact_global_preferred_guard():
    assert saved.SAVED == (3, 5, 11, 15, 17, 23, 27, 29, 35, 39, 43, 47, 51, 55, 59)
    for selected, expected in [(set(), True), (set(saved.SAVED), True), ({5}, False), (set(range(3,60,4)), False)]:
        policy = SimpleNamespace(layers=[SimpleNamespace(gradient_checkpointing=i not in selected) for i in range(60)])
        assert not eval(saved.GUARD, dict(self=policy, _saved_global_layers=saved.SAVED)) is expected


def test_middle_saved_layer_hook_preserves_native_cursor_and_bf16_gradients(monkeypatch):
    path = Path(__file__).parent / 'research/sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py'
    spec = importlib.util.spec_from_file_location('saved_global_cursor', path)
    cursor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cursor)
    torch.manual_seed(21)
    matrices = [torch.randn(16,16,dtype=torch.bfloat16).requires_grad_() for _ in range(4)]
    inputs = torch.randn(1,13,16,dtype=torch.bfloat16)
    incoming = torch.randn_like(inputs)
    baseline_x = inputs.detach().requires_grad_()
    baseline = baseline_x
    for matrix in matrices:
        baseline = checkpoint(lambda x, w=matrix:x+(x@w).tanh(), baseline, use_reentrant=False)
    expected = torch.autograd.grad(baseline, (baseline_x,*matrices), incoming)
    backend = SimpleNamespace(drain=lambda:None,check_input=lambda r:None,gather=lambda r:None,
        make_ready=lambda r:None,check_peak=lambda:None,select=lambda *a:None,lease=lambda *a:None,
        end_lease=lambda *a:None,clear_prepared=lambda:None,retire=lambda r:None,validate=lambda r:None,
        retain_after_failure=lambda error:None)
    weights = cursor.GroupWeights(backend, lambda *a:None, enabled=True)
    # Isolate group4's DAG while retaining the actual layer/VJP cursor checks.
    weights.cursor.windows = (('forward',4),('backward',4))
    flushes = []
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda:flushes.append(weights.cursor.stage))
    old_recompute = weights.recompute
    class Layer(torch.nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.gradient_checkpointing = True
        def forward(self, x):
            weights.enter_layer(self.index)
            return x+(x@matrices[self.index-4]).tanh()
    layers = [Layer(i) for i in range(60)]
    def group(x):
        for layer in layers[4:8]:
            x = checkpoint(layer, x, use_reentrant=False) if layer.gradient_checkpointing else layer(x)
        return x
    def visit(gradient, index):
        with weights.vjp(index):
            return gradient
    handles = [m.register_hook(lambda g, i=i:visit(g,i+4)) for i,m in enumerate(matrices)]
    old = [layer.forward for layer in layers]
    with saved.binding(SimpleNamespace(text_model=SimpleNamespace(layers=layers)), weights, enabled=True) as stats:
        weights.begin('forward',4)
        with torch.no_grad():
            group(inputs)
        weights.retire()
        weights.begin('backward',4)
        x = inputs.detach().requires_grad_()
        with set_checkpoint_early_stop(False):
            with weights.recompute():
                result = group(x)
            actual = torch.autograd.grad(result, (x,*matrices), incoming)
        assert weights.cursor.layers == [7,6,5,4]
        weights.backward_complete()
        weights.retire()
    for handle in handles:
        handle.remove()
    assert stats['saved_tail_entries'] == 1 and stats['restored']
    assert stats['inactive_cache_flushes'] == 1 and flushes == ['inner_backward']
    assert weights.recompute == old_recompute
    assert all(layer.gradient_checkpointing and layer.forward == method for layer,method in zip(layers,old))
    torch.testing.assert_close(result, baseline, rtol=0, atol=0)
    for a,b in zip(actual,expected):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
