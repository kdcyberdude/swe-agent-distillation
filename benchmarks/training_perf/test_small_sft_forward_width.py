"""Keep the existing online equations and cover ragged query rows once."""
from types import SimpleNamespace
import inspect

import pytest
import torch

from benchmarks.training_perf import small_sft_forward_width as candidate
from benchmarks.training_perf import small_sft_forward_width_probe as probe


@pytest.mark.parametrize('case', candidate.CONFIGS)
@pytest.mark.parametrize('length', [17, 65])
def test_ragged_output_and_contraction_coverage(monkeypatch, case, length):
    query = torch.arange(length * 8 * 512).reshape(1, length, 8, 512).bfloat16()
    shared = torch.zeros((1, length, 1, 512), dtype=torch.bfloat16).expand_as(query)
    writes = torch.zeros(query.shape, dtype=torch.uint8)
    rows, contraction, warps = candidate.CONFIGS[case]

    class Kernel:
        def __getitem__(self, grid):
            def launch(q, k, v, output, lse, tokens, *args, **kwargs):
                assert args[6:] == (rows, 64, contraction)
                assert kwargs == dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
                assert sorted(d for block in range(512 // contraction)
                              for d in range(block * contraction, (block + 1) * contraction)) == list(range(512))
                for block in range(grid[0]):
                    start, stop = block * rows, min((block + 1) * rows, tokens)
                    output[:, start:stop] = q[:, start:stop]
                    writes[:, start:stop] += 1
                lse.zero_()
                return None
            return launch

    monkeypatch.setattr(candidate, 'native', lambda: SimpleNamespace(kernel=lambda: Kernel()))
    output, _, _ = candidate.forward(torch, query, shared, shared, case=case)
    assert torch.equal(output, query) and torch.all(writes == 1)


def test_native_bf16_fp32_equations_are_used_without_rewriting():
    text = candidate.source()
    assert 'score=tl.dot(q,k,score)' in text
    assert 'numerator=tl.dot(probability.to(tl.bfloat16),value,numerator*alpha[:,None])' in text
    assert 'out_dtype=tl.float16' not in text


def test_explicit_case_required():
    with pytest.raises(ValueError, match='Explicit'):
        candidate.forward(None, None, None, None, case='unbounded')


def test_screen_preserves_control_and_value_layout():
    original = inspect.getsource(probe.parent.main)
    changed = probe.rewrite(original)
    assert "['control_before', *native_cases, *candidate.CONFIGS, 'control_after']" in changed
    assert "transpose(1, 2).contiguous()" in changed
    assert "native_cases = {}" in changed
    assert changed.replace('import small_sft_forward_width as candidate',
                           'import small_sft_forward_resources as candidate').replace(
                               'native_cases = {}',
                               "native_cases = {'native_w16': (64, 16), 'native_m32w8': (32, 8), 'native_m32w16': (32, 16)}") == original
