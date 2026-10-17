from contextlib import contextmanager
from types import SimpleNamespace

import torch

from benchmarks.training_perf import large_sft_mlp_lt as mlp
from benchmarks.training_perf import large_sft_async_cache_run as parent


def test_actual_owner_autograd_and_transport_freshness_are_preserved(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction',False)
    monkeypatch.setattr(mlp,'REPORTS',[])
    weight = torch.arange(6,dtype=torch.bfloat16).reshape(3,2)
    owner = SimpleNamespace(torch=torch,device=torch.device('cpu'),generation=7,
        validate=lambda spec:None,raw=lambda spec,stem:(None,None),
        decode_weight=lambda q,s:weight,
        native=SimpleNamespace(_native_forward=lambda x,spec:x@weight.T))
    owned = parent.base.load(parent.base.RESEARCH/
        'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','mlp_lt_actual_owner_CPU')
    function = owned.owner_function(owner)
    def forward(*args):return function
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(
        down_proj=SimpleNamespace(forward=forward)))]))
    transport = parent.base.load(parent.base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py','mlp_lt_actual_transport_CPU')
    backend = object.__new__(transport.GPUTransport)
    backend.owner,backend.original_raw = owner,owner.raw
    backend.failed,backend.replacement,backend.rows = False,None,{}
    backend.raw = lambda spec,stem:(None,None)
    calls = []
    @contextmanager
    def vjp(layer):
        calls.append(layer)
        yield
    weights = SimpleNamespace(backend=backend,failed=False,cursor=SimpleNamespace(window=None),vjp=vjp)
    descriptor = function.__dict__['backward']
    old_binding = backend.binding
    with mlp.scope(policy,weights,dict(operation=dict(actual_tokens=[1]*6))):
        with backend.binding(function,weights):
            x = torch.ones(2,2,dtype=torch.bfloat16,requires_grad=True)
            spec = dict(layer=2,stem='model.language_model.layers.2.mlp.gate_proj',shape=(3,2))
            y = function.apply(x,spec)
            incoming = torch.ones_like(y)
            grad, = torch.autograd.grad(y,x,incoming)
            assert torch.equal(grad,incoming@weight)
    assert calls == [2]
    assert function.__dict__['backward'] is descriptor
    assert backend.binding == old_binding
    assert owner.raw is backend.original_raw
    assert mlp.REPORTS == [dict(objective=0,rank=None,eligible_calls=0,native_fallback_calls=1,
        native_warm_calls_checked=0,native_warm_elements_checked=0,closed=True,failed=False)]
