from types import SimpleNamespace

import pytest
import torch

import small_sft62_fullqk_forward as candidate


@pytest.mark.parametrize('case', candidate.CONFIGS)
def test_original_complete_qk_kernel_and_ragged_geometry(monkeypatch, case):
    q = torch.empty(1, 73, 8, 512, dtype=torch.bfloat16)
    k, v = [torch.empty(1, 73, 1, 512, dtype=torch.bfloat16).expand_as(q) for _ in range(2)]
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))
                return 'resource-record'
            return launch
    monkeypatch.setattr(candidate, 'provider', lambda: SimpleNamespace(kernel=Kernel))
    y, lse, resource = candidate.forward(torch, q, k, v, case=case)
    rows, columns, reduction, warps = candidate.CONFIGS[case]
    grid, args, kwargs = calls[0]
    assert grid == ((73+rows-1)//rows, 8)
    assert args[:3] == (q, k, v) and args[-3:] == (rows, columns, reduction)
    assert kwargs == dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
    assert 512 % reduction == 0 and 512//reduction in (1, 2)
    assert y.shape == q.shape and y.dtype == q.dtype and lse.shape == (1, 8, 73)
    assert lse.dtype == torch.float32 and resource == 'resource-record'


def test_no_new_kernel_equations():
    source = candidate.provider().SOURCE
    assert 'for part in range(512//R):' in source
    assert 'score=tl.dot(q,k,score)' in source
    assert 'numerator=tl.dot(probability.to(tl.bfloat16),value,numerator*alpha[:,None])' in source
    assert 'keys[None,:]<=rows[:,None]' in source


def test_probe_keeps_oracle_and_full_natural_context():
    from small_sft62_fullqk_probe import source
    text = source()
    compile(text, 'SM89_actual_probe', 'exec')
    assert 'torch.cuda.set_device(2)' in text and 'device=2, native_layout=a.case' in text
    assert 'y[0, rows], ref_y' in text and "for _ in range(7):" in text
    assert 'if resources[\'spills\']' in text
