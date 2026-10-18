import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from benchmarks.training_perf import small_sft_sparse_global_capture as candidate
from benchmarks.training_perf import small_sft_sparse_global_capture_run as worker


def test_capture_preserves_output_gradient_and_registry(tmp_path):
    def native(module, q, k, v, mask, **kwargs):
        return q.transpose(1, 2) * 2, None
    registry = {'sdpa': native}
    gemma = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry)
    module = SimpleNamespace(layer_idx=34, is_sliding=False, head_dim=512, is_causal=True)
    q = torch.randn(1, 8, 17, 512, dtype=torch.bfloat16, requires_grad=True)
    k = v = torch.randn(1, 1, 17, 512, dtype=torch.bfloat16)
    incoming = torch.zeros(1, 17, 8, 512, dtype=torch.bfloat16)
    incoming[:, -1] = 1
    output = tmp_path / 'capture'
    with candidate.binding(torch, gemma, output) as state:
        y, _ = registry['sdpa'](module, q, k, v, None, scaling=1., dropout=0.)
        actual = torch.autograd.grad(y, q, incoming)[0]
        torch.testing.assert_close(actual, incoming.transpose(1, 2) * 2, rtol=0, atol=0)
        assert state['closed'] and state['density'][0]['nonzero_query_rows'] == 1
    assert registry['sdpa'] is native
    saved = load_file(str(output / 'operands.safetensors'))
    assert set(saved) == {'query', 'key', 'value', 'incoming'}
    assert torch.equal(saved['incoming'], incoming) and torch.equal(saved['query'], q)
    metadata = json.loads((output / 'metadata.json').read_text())
    assert metadata['sha256'] == hashlib.sha256((output / 'operands.safetensors').read_bytes()).hexdigest()


def test_runner_source_inverse():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    compile(worker.rewrite(source), 'sparse_capture_runner', 'exec')
