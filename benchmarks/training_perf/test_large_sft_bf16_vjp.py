from types import MethodType,SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_bf16_vjp as vjp
from benchmarks.training_perf import large_sft_heterogeneous_bf16_run as worker


@pytest.mark.parametrize('rank,stem,fast',[(2,'mlp.gate_proj',True),(2,'mlp.down_proj',False),(5,'mlp.gate_proj',False)])
def test_owner_substitution_keeps_exact_native_guards_function_forward_and_gradients(monkeypatch,rank,stem,fast):
    torch.manual_seed(77)
    weight = torch.randn(16,8,dtype=torch.bfloat16)
    native = SimpleNamespace(_native_forward=lambda x,s:x@weight.T)
    owner = SimpleNamespace(torch=torch,native=native,device=weight.device,generation=1,
        validate=lambda spec:None,raw=lambda spec,stem:(None,None),decode_weight=lambda *a:weight)
    original = vjp.base.load(vjp.base.RESEARCH/'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','vjp_test_owner')
    function = original.owner_function(owner)
    def forward(module,inputs):return function.apply(inputs,module.spec)
    module = SimpleNamespace(spec=dict(layer=59,stem='model.layers.59.'+stem,shape=[16,8]))
    module.forward = MethodType(forward,module)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=module))]))
    weights = SimpleNamespace(backend=SimpleNamespace(owner=owner),failed=False)
    monkeypatch.setattr(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction',False)
    monkeypatch.setattr(vjp.mm,'matmul',lambda torch,a,b,unused,**kw:a@b)
    inputs = torch.randn(1,13,8,dtype=torch.bfloat16).requires_grad_()
    incoming = torch.randn(1,13,16,dtype=torch.bfloat16)
    expected = module.forward(inputs);gradient, = torch.autograd.grad(expected,inputs,incoming)
    old = function.__dict__['backward'];old_forward = function.__dict__['forward']
    with vjp.binding(policy,weights,rank=rank,enabled=True) as stats:
        actual = module.forward(inputs);observed, = torch.autograd.grad(actual,inputs,incoming)
    assert torch.equal(actual,expected) and torch.equal(observed,gradient)
    assert function.__dict__['forward'] is old_forward and function.__dict__['backward'] is old
    assert stats['restored'] and stats['fast_calls'] == int(fast)


def test_composed_worker_preserves_source_inverse_and_matched_trajectory_gate(monkeypatch):
    monkeypatch.setenv('LOCAL_RANK','2')
    run = worker.make_run(dict(norm_native_reductions=False,capture_actual_linear_VJP=False,
        saved_decoders_per_group={str(i):1 for i in range(6)}),SimpleNamespace(),object())
    assert run.sft600_source_inverse_verified
