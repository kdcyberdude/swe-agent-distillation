from types import SimpleNamespace

import pytest
import torch

import small_sft62_resident_q_forward as candidate
import small_sft62_resident_q_probe as probe


def test_all_eight_query_fragments_precede_loop_with_original_score_order():
    text = candidate.source()
    outside, inside = text.split('    for start in range(', 1)
    assert outside.count('=tl.load(Q+') == 8 and 'tl.load(Q+' not in inside
    assert inside.count('score=tl.dot(') == 8
    assert [inside.index(f'score=tl.dot(q{i},k,score)') for i in range(8)] == sorted(
        inside.index(f'score=tl.dot(q{i},k,score)') for i in range(8))
    assert 'probability.to(tl.bfloat16)' in inside and 'keys[None,:]<=rows[:,None]' in inside
    compile(probe.source(), 'resident_actual_oracle', 'exec')


@pytest.mark.parametrize('case', candidate.CONFIGS)
def test_fixed_reduction_geometry_and_original_outputs(monkeypatch, case):
    calls = []
    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls.append((grid, args, kwargs))
                return 'resources'
            return launch
    monkeypatch.setattr(candidate, 'kernel', Kernel)
    q = torch.empty(1, 73, 8, 512, dtype=torch.bfloat16)
    k = torch.empty(1, 73, 1, 512, dtype=torch.bfloat16).expand_as(q)
    y, lse, resource = candidate.forward(torch, q, k, k, case=case)
    grid, args, kwargs = calls[0]
    rows = candidate.CONFIGS[case]
    assert grid == ((73+rows-1)//rows, 8) and args[-3:] == (rows, 64, 64)
    assert kwargs == dict(num_warps=8, num_stages=1, enable_fp_fusion=False)
    assert y.shape == q.shape and y.dtype == q.dtype and lse.shape == (1, 8, 73)
    assert lse.dtype == torch.float32 and resource == 'resources'
