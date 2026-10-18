"""CPU proof cases for eliding zero-incoming QK reconstruction only."""
import importlib.util
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('sparse_score', HERE / 'small_sft_sparse_score.py')
sparse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sparse)


@pytest.mark.parametrize('active_rows', [[], [0, 3, 8], list(range(9))])
def test_full_gradient_products_preserved(active_rows):
    generator = torch.Generator().manual_seed(17)
    q, k, v, g = [torch.randn((9, 16), generator=generator).to(torch.bfloat16).float() for _ in range(4)]
    g[[i for i in range(9) if i not in active_rows]] = 0
    mask = torch.ones((9, 9), dtype=torch.bool).tril()
    probability = (q @ k.T).masked_fill(~mask, -torch.inf).softmax(-1)
    output = probability @ v
    delta = (output * g).sum(-1)
    dp = g @ v.T
    ds = probability * (dp - delta[:, None])
    active = g.ne(0).any(-1)
    reconstructed = probability.clone()
    reconstructed[~active] = 0
    candidate_ds = reconstructed * (dp - delta[:, None])
    assert torch.equal(candidate_ds, ds)
    # Each product retains all rows, including when every incoming row is zero.
    for actual, expected in [(candidate_ds @ k, ds @ k),
                             (candidate_ds.T @ q, ds.T @ q),
                             (reconstructed.T @ g, probability.T @ g)]:
        assert actual.shape == (9, 16) and torch.equal(actual, expected)
    assert dp.shape == (9, 9)


def test_exact_source_contract_and_reject_changed_loop():
    parent = sparse.module()
    assert 'dp=tl.dot(g,v,dp)' in parent.SOURCE
    assert parent.SOURCE.index('dp=tl.dot(g,v,dp)') < parent.SOURCE.index('if tl.sum(active')
    with pytest.raises(ValueError, match='Exact original'):
        sparse.rewrite(parent.SOURCE)


def test_probe_preserves_original_numerical_policy():
    path = HERE / 'small_sft_sparse_score_probe.py'
    spec = importlib.util.spec_from_file_location('sparse_score_probe', path)
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    source = (HERE / 'research/small_sft_util50_workspace_probe.py').read_text()
    changed = probe.rewrite(source)
    assert "info['stride']" in changed and 'for tile in (0, 1):' in changed
    assert source[source.index('POLICY ='):source.index('\n\n\ndef load')] in changed
    with pytest.raises(ValueError, match='Exact original'):
        probe.rewrite(changed)
