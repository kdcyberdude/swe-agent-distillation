"""Ragged launch/feature coverage and exact source changes for resource screens."""
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import small_sft_forward_resources as candidate


@pytest.mark.parametrize('case', list(candidate.CONFIGS))
@pytest.mark.parametrize('length', [17, 65, 129])
def test_launch_covers_each_output_and_lse_once(monkeypatch, case, length):
    q = torch.arange(length * 8 * 512).reshape(1, length, 8, 512).bfloat16()
    k, v = [torch.zeros((1, length, 1, 512), dtype=torch.bfloat16).expand_as(q) for _ in range(2)]
    writes = torch.zeros(q.shape, dtype=torch.uint8)
    lse_writes = torch.zeros((1, 8, length), dtype=torch.uint8)

    class Kernel:
        def __getitem__(self, grid):
            def run(query, key, value, output, lse, tokens, *args, **kwargs):
                rows, columns, contraction, width, order = args[6:]
                assert contraction == 64 and columns == 64 and not kwargs['enable_fp_fusion']
                blocks = (tokens + rows - 1) // rows
                assert grid == ((blocks * 8, 1, 512 // width) if order else (blocks, 8, 512 // width))
                for px in range(grid[0]):
                    for py in range(grid[1]):
                        block, head = (blocks - 1 - px // 8, px % 8) if order else (px, py)
                        start, end = block * rows, min((block + 1) * rows, tokens)
                        for part in range(grid[2]):
                            a, b = part * width, (part + 1) * width
                            output[:, start:end, head, a:b] = query[:, start:end, head, a:b]
                            writes[:, start:end, head, a:b] += 1
                            if part == 0:
                                lse[:, head, start:end] = 0
                                lse_writes[:, head, start:end] += 1
                return SimpleNamespace(n_regs=0)
            return run
    monkeypatch.setattr(candidate, 'kernel', lambda: Kernel())
    output, lse, _ = candidate.forward(torch, q, k, v, case=case)
    torch.testing.assert_close(output, q, rtol=0, atol=0)
    assert torch.all(writes == 1) and torch.all(lse_writes == 1) and torch.all(lse == 0)


def test_source_inverse_preserves_all_other_math():
    text = candidate.source()
    assert 'for part in range(512//R)' in text
    for before, after in reversed(candidate.EDITS):
        text = text.replace(after, before, 1)
    assert text == candidate.native().SOURCE


def test_explicit_case_required():
    with pytest.raises(ValueError, match='Explicit'):
        candidate.forward(None, None, None, None, case='unbounded')
