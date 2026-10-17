from types import MethodType,SimpleNamespace
import inspect
from contextlib import contextmanager

import pytest
import torch

from benchmarks.training_perf import large_sft_vjp_capture as capture


@pytest.mark.parametrize('cycle',[0,2])
def test_capture_preserves_returned_gradient_and_restores_descriptor(tmp_path,cycle):
    torch.manual_seed(7)
    matrix = torch.randn(8,16,dtype=torch.bfloat16)
    owner = object()
    class OwnerFixedBase(torch.autograd.Function):
        @staticmethod
        def forward(ctx,inputs,spec):
            assert owner is weights.backend.owner
            ctx.spec,ctx.owner_generation = spec,1
            return inputs@matrix
        @staticmethod
        def backward(ctx,incoming):
            return incoming@matrix.T,None
    function = OwnerFixedBase
    def forward(module,inputs):return function.apply(inputs,module.spec)
    module = SimpleNamespace(spec=dict(layer=59,stem='model.layers.59.mlp.down_proj'))
    module.forward = MethodType(forward,module)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=module))]))
    weights = SimpleNamespace(epoch=61,failed=False,backend=SimpleNamespace(owner=owner),
                              cursor=SimpleNamespace(windows=[None]*120))
    inputs = torch.randn(1,1037,8,dtype=torch.bfloat16).requires_grad_()
    incoming = torch.randn(1,1037,16,dtype=torch.bfloat16)
    expected, = torch.autograd.grad(module.forward(inputs),inputs,incoming)
    original = function.__dict__['backward']
    with capture.binding(policy,torch,weights,tmp_path,2,objective_index=cycle,enabled=True) as stats:
        assert inspect.getclosurevars(function.backward).nonlocals['owner'] is owner
        actual, = torch.autograd.grad(module.forward(inputs),inputs,incoming)
        torch.autograd.grad(module.forward(inputs),inputs,incoming)
    assert torch.equal(actual,expected) and stats['restored'] and stats['captures'] == 1
    assert function.__dict__['backward'] is original
    from safetensors.torch import load_file
    path, = (tmp_path/'linear-vjp-captures').glob('*.safetensors')
    saved = load_file(path)
    assert torch.equal(saved['incoming'],incoming.reshape(-1,16)[:1024])
    assert torch.equal(saved['native_gradient'],expected.reshape(-1,8)[:1024])


def test_other_ranks_do_not_inspect_or_modify_owner(tmp_path):
    with capture.binding(None,None,None,tmp_path,5,objective_index=0,enabled=True) as stats:pass
    assert stats['restored'] and stats['captures'] == 0 and not list(tmp_path.iterdir())


def test_objective_indices_survive_fresh_owner_epochs(tmp_path,monkeypatch):
    from benchmarks.training_perf import large_sft_vjp_capture_run as worker
    seen = []
    @contextmanager
    def mlp(*args,**kwargs):yield {}
    @contextmanager
    def tap(*args,objective_index,**kwargs):
        seen.append(objective_index)
        yield {}
    monkeypatch.setattr(worker,'OBJECTIVES',{})
    monkeypatch.setattr(worker.parent,'mlp_binding',mlp)
    monkeypatch.setattr(worker.capture,'binding',tap)
    monkeypatch.setenv('LARGE_SFT_VJP_CAPTURE_OUTPUT',str(tmp_path))
    monkeypatch.setenv('LOCAL_RANK','2')
    for _ in range(3):
        with worker.mlp_binding(None,None,SimpleNamespace(epoch=0),enabled=True):pass
    assert seen == [0,1,2]


def test_failed_transport_keeps_guarded_binding_and_original_error(tmp_path):
    owner = object()
    class OwnerFixedBase:
        @staticmethod
        def forward(*args):return owner
        @staticmethod
        def backward(*args):raise AssertionError('unused')
    function = OwnerFixedBase
    def forward(module,inputs):return function.apply(inputs)
    module = SimpleNamespace();module.forward = MethodType(forward,module)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=module))]))
    weights = SimpleNamespace(backend=SimpleNamespace(owner=owner),failed=False)
    guarded = staticmethod(lambda *args:None)
    with pytest.raises(RuntimeError,match='first local error'):
        with capture.binding(policy,None,weights,tmp_path,2,objective_index=0,enabled=True) as stats:
            function.backward = guarded
            weights.failed = True
            raise RuntimeError('first local error')
    assert function.__dict__['backward'] is guarded
    assert stats['failed_transport_binding_retained'] and not stats['restored']
