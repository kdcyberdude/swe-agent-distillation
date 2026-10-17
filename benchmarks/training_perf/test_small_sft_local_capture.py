"""Actual local capture preserves gradients, owned storage and private recipe."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pytest
from safetensors.torch import load_file

from benchmarks.training_perf import small_sft_local_capture as capture


@pytest.mark.parametrize('csr', [False, True])
def test_owned_capture_and_registry(tmp_path, csr):
    def native(module, q, k, v, mask, **kwargs):
        return q.transpose(1, 2)*2, None
    registry = {'sdpa': native}
    gemma = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry)
    module = SimpleNamespace(layer_idx=1, is_sliding=True, head_dim=256, is_causal=True)
    q = torch.randn(1, 8, 17, 256, dtype=torch.bfloat16, requires_grad=True)
    k = v = torch.randn(1, 1, 17, 256, dtype=torch.bfloat16)
    g = torch.ones(1, 17, 8, 256, dtype=torch.bfloat16)
    mask = torch.ones(1, 1, 17, 17, dtype=torch.bool).tril()
    if csr:
        mask = mask.to_sparse_csr()
    with capture.binding(torch, gemma, tmp_path/'capture') as state:
        y, _ = registry['sdpa'](module, q, k, v, mask, scaling=1., dropout=0.)
        dx = torch.autograd.grad(y, q, g)[0]
        assert torch.equal(dx, g.transpose(1, 2)*2) and state['closed']
    assert registry['sdpa'] is native
    data = load_file(str(tmp_path/'capture/operands.safetensors'))
    assert torch.equal(data['query'], q) and torch.equal(data['upstream_gradient'], g)
    assert torch.equal(data['key'], k) and torch.equal(data['value'], v)
    meta = json.loads((tmp_path/'capture/metadata.json').read_text())
    assert meta['sha256'] == capture.sha(tmp_path/'capture/operands.safetensors')
    assert meta['mask_rows_sha256'] == capture.sha(tmp_path/'capture/mask-rows.safetensors')


def test_source_composition(monkeypatch):
    here = Path(__file__).resolve().parent
    monkeypatch.syspath_prepend(str(here))
    path = here/'small_sft_local_capture_run.py'
    spec = importlib.util.spec_from_file_location('local_capture_worker', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    changed = worker.rewrite((here/'small_sft_forward_cache_run.py').read_text())
    assert "'../small_sft_sparse_score_selected.py'" in changed
    compile(changed, 'local_capture_recipe', 'exec')
