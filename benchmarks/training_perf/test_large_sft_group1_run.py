from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import large_sft_group1_run as candidate


def test_single_layer_windows_preserve_raw_order_and_full60_backward():
    cursor = candidate.cursor(candidate.base.load(candidate.base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','cursor1_test'))
    events = []
    backend = SimpleNamespace(**{name:(lambda *a:None) for name in ('drain','check_input',
        'make_ready','check_peak','select','lease','end_lease','clear_prepared','retire',
        'validate','retain_after_failure')},gather=lambda row:events.append((row['layer'],row['slot'])))
    weights = cursor.GroupWeights(backend,lambda *a:None,enabled=True)
    assert len(weights.cursor.windows) == 120
    for layer in range(60):
        weights.begin('forward',layer);weights.enter_layer(layer);weights.retire()
    for layer in reversed(range(60)):
        weights.begin('backward',layer)
        with weights.recompute():weights.enter_layer(layer)
        weights.enter_layer(layer)
        with weights.vjp(layer):pass
        weights.backward_complete();weights.retire()
    assert events == [(i,i % 4) for i in [*range(60),*reversed(range(60))]]
    assert weights.cursor.index == 120 and not weights.rows


@pytest.mark.parametrize('length',[13,1024,1037,2051])
def test_native_mlp_graph_retention_matches_checkpointed_bf16_vjp_and_restores(length):
    torch.manual_seed(21)
    matrices = [torch.randn(16,32,dtype=torch.bfloat16),torch.randn(32,16,dtype=torch.bfloat16)]
    class MLP(torch.nn.Module):
        def _original_forward(self, module, x):
            return torch.nn.functional.gelu(x@matrices[0],approximate='tanh')@matrices[1]
        def forward(self,x):
            return torch.cat([checkpoint(self._original_forward,self,part,use_reentrant=False,
                preserve_rng_state=False) for part in x.split(1024,dim=-2)],dim=-2)
    module = MLP();original = module.forward
    inputs = torch.randn(1,length,16,dtype=torch.bfloat16).requires_grad_()
    incoming = torch.randn_like(inputs)
    expected = module(inputs);gradient, = torch.autograd.grad(expected,inputs,incoming)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)]))
    with candidate.mlp_binding(policy,torch,None,enabled=True) as stats:
        actual = module(inputs);observed, = torch.autograd.grad(actual,inputs,incoming)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(observed,gradient,rtol=0,atol=0)
    assert stats['restored'] and module.forward == original


def test_worker_keeps_original_source_inverse(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    run = candidate.make_run(dict(norm_native_reductions=False,
        saved_decoders_per_group={str(i):1 for i in range(6)}),SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified
