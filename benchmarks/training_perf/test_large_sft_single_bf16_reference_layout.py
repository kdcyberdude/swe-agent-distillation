from types import SimpleNamespace

import torch

from benchmarks.training_perf import large_sft_single_bf16_token_probe as module


def test_saved_full_reference_preserves_noncontiguous_logical_values(monkeypatch):
    values=[(torch.arange(24,dtype=torch.float32)+i).reshape(2,3,4).transpose(0,1) for i in range(4)]
    assert all(not x.is_contiguous() for x in values)
    operation=SimpleNamespace(forward=lambda *args:values[0],vjp=lambda *args:values[1:])
    monkeypatch.setattr(module.candidate.single,'create',lambda torch,enabled:operation)
    result=module.full_reference(torch,None,None,None,None)
    assert list(result)==['Y','gQ','gK','gV']
    for actual,original in zip(result.values(),values):
        assert actual.is_contiguous() and torch.equal(actual,original)
