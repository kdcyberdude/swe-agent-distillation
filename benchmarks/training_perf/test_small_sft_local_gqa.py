"""Native GQA dispatch, BF16 per-head reduction and checkpoint one-use on CPU."""
from pathlib import Path

import pytest
import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts

from benchmarks.training_perf import small_sft_local_gqa as candidate


@pytest.mark.parametrize('needs_k', [False, True])
@pytest.mark.parametrize('cache', [False, True])
def test_native_shared_inputs_reduction_and_checkpoint(needs_k, cache):
    calls = []

    def forward(q, k, v, cuq, cuk, nq, nk, dropout, causal, debug, **kwargs):
        assert q.shape[2] == 8 and k.shape[2] == v.shape[2] == 1
        assert dropout == 0. and causal and not debug
        assert kwargs == dict(scale=1., window_size_left=511, window_size_right=0)
        calls.append('forward')
        return q*k+v, torch.zeros(1, 8, q.shape[1]), torch.zeros((), dtype=torch.int64), torch.zeros((), dtype=torch.int64), torch.empty(0)

    def backward(g, q, k, v, out, lse, cuq, cuk, nq, nk, dropout, causal, seed, offset, **kwargs):
        assert k.shape[2] == v.shape[2] == 1
        calls.append('backward')
        return g*k, (g*q).sum(2, keepdim=True), g.sum(2, keepdim=True)

    library = torch.library.Library('aten', 'IMPL', 'CPU')
    library.impl('_flash_attention_forward', forward)
    library.impl('_flash_attention_backward', backward)
    try:
        results = []
        for actual in (False, True):
            torch.manual_seed(221)
            q = torch.randn(1, 8, 7, 256, dtype=torch.bfloat16).requires_grad_()
            k = torch.randn(1, 1, 7, 256, dtype=torch.bfloat16).requires_grad_(needs_k)
            v = torch.randn_like(k).requires_grad_()
            attention = candidate.create(torch, mask=None, enabled=True)
            closure = dict(zip(attention.__code__.co_freevars, (c.cell_contents for c in attention.__closure__)))
            flash = closure['Flash']

            def function(q, k, v):
                y = flash.apply(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2) if actual else q*k+v
                return y.square()

            kwargs = dict(use_reentrant=False)
            if cache:
                kwargs['context_fn'] = lambda: create_selective_checkpoint_contexts([torch.ops.aten._flash_attention_forward.default])
            output = checkpoint(function, q, k, v, **kwargs)
            output.sum().backward()
            results.append((output.detach(), q.grad, k.grad, v.grad))
        for control, value in zip(*results):
            assert (control is None and value is None) or torch.equal(control, value)
        assert calls.count('backward') == 1 and calls.count('forward') == (1 if cache else 2)
    finally:
        library._destroy()


def test_optin_and_source_contract():
    with pytest.raises(ValueError, match='Explicit'):
        candidate.create(None, mask=None)
    source = Path(candidate.__file__).with_name('small_sft_flash_attention.py').read_text()
    changed = candidate.rewrite(source)
    assert '.contiguous()' not in changed
    with pytest.raises(ValueError, match='Exact original'):
        candidate.rewrite(changed)


def test_original_full_input_probe_and_policy_preserved():
    from benchmarks.training_perf import small_sft_local_gqa_probe as probe
    source = (Path(candidate.__file__).parent / 'research/sft_mfu_20261013/attention_probe.py').read_text()
    changed = probe.rewrite(source)
    assert source[source.index('POLICY ='):source.index('\n\n\ndef sha')] in changed
    assert "functions={'current_flash':window,'direct_native_gqa':" in changed
    assert "byte_checks['current_vs_GQA']" in changed and "'current_repeat'" in changed
    compile(changed, 'local_gqa_reference_composition', 'exec')
