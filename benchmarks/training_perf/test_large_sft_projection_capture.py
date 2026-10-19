from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from benchmarks.training_perf import large_sft_projection_capture as capture


@pytest.mark.parametrize('rank', [2, 5, 0])
def test_actual_projection_capture_is_once_and_does_not_mutate(monkeypatch, tmp_path, rank):
    @contextmanager
    def unchanged(*args, **kwargs):
        yield {}
    monkeypatch.setattr(capture.qkv, 'binding', unchanged)
    calls = []
    def forward(inputs, spec):
        calls.append(spec['layer'])
        return inputs[..., :4].clone()
    native = SimpleNamespace(_native_forward=forward)
    inputs = torch.arange(1100*8).reshape(1, 1100, 8).to(torch.bfloat16)
    before = inputs.clone()
    with capture.binding(None, native, output=tmp_path, rank=rank, enabled=True):
        for layer in (58, 59, 58):
            spec = dict(layer=layer, stem=f'layers.{layer}.k_proj')
            actual = native._native_forward(inputs, spec)
            assert torch.equal(actual, before[..., :4])
    assert native._native_forward is forward and calls == [58, 59, 58]
    assert torch.equal(inputs, before)
    assert len(list(tmp_path.glob('*.safetensors'))) == (2 if rank in (2, 5) else 0)
    if rank in (2, 5):
        path = tmp_path / f'rank{rank}.layer58.actual-K.safetensors'
        tensors = load_file(str(path))
        record = json.loads(path.with_suffix('.json').read_text())
        assert torch.equal(tensors['inputs'], inputs)
        assert torch.equal(tensors['candidate_K'], inputs[:, record['rows'], :4])
