"""Diagnostic composition keeps the current arithmetic and records CPU bounds."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import torch

HERE = Path(__file__).resolve().parent


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('unbind_profile_test', HERE/'small_sft_unbind_profile_run.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_profile_source_preserves_owned_recipe(monkeypatch):
    module = load(monkeypatch)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = module.rewrite(source)
    assert '_call_scopes.configure(module)' in changed and '_shape_native=_shape_native' in changed
    assert 'with unbind.binding(gemma, enabled=True)' in changed
    assert "'../small_sft_zero_reconstruction_binding.py'" in changed
    compile(changed, 'current_profile_recipe', 'exec')


def test_cpu_values_and_anchor_bounds(monkeypatch, tmp_path):
    module = load(monkeypatch)
    inputs = torch.arange(16, dtype=torch.bfloat16, requires_grad=True)
    incoming = torch.ones_like(inputs)
    expected = ((inputs+inputs)*inputs).detach()
    native = SimpleNamespace(main=lambda: (inputs+inputs)*inputs)
    wrapped = module.native_scopes(native, torch, tmp_path, 0)
    output = wrapped.main()
    assert torch.equal(output.detach(), expected)
    output.backward(incoming)
    assert torch.equal(inputs.grad, 4*inputs.detach())
    import json
    receipt = json.loads((tmp_path/'rank0.shape-scopes.json').read_text())
    assert receipt['completed'] and receipt['counts'] and receipt['anchors']
    assert all(row['wall_before_ns'] <= row['wall_entered_ns'] for row in receipt['anchors'])
    assert not torch.cuda.is_initialized()
