from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_paired_mlp as candidate


def test_physical_forward_keeps_original1024_calls_owned_output_and_restores():
    observed = []
    def operation(a,c,b,*args,**kwargs):
        assert a.shape[0] == 1024 and c is not None
        observed.append((c.storage_offset(),args[5]))
        c.copy_(a@b)
        return c
    marlin = SimpleNamespace(ops=SimpleNamespace(marlin_gemm=operation),
        marlin_make_workspace_new=lambda device:object())
    def apply(inputs,weight,scales,zero,workspace,wtype,**kwargs):
        result = marlin.ops.marlin_gemm(inputs.reshape(-1,8),None,weight,
            None,None,None,None,None,workspace,wtype,size_m=inputs.shape[-2],size_n=12,size_k=8)
        return result.reshape(1,inputs.shape[-2],12)
    marlin.apply_gptq_marlin_linear = apply
    generator = torch.Generator().manual_seed(23)
    x = torch.randn((1,2048,8),generator=generator,dtype=torch.bfloat16)
    weight = torch.randn((8,12),generator=generator,dtype=torch.bfloat16)
    workspace = object()
    with torch.no_grad(),candidate.physical_forward(torch,marlin) as stats:
        result = marlin.apply_gptq_marlin_linear(x,weight,None,None,workspace,None,
            output_size_per_partition=12)
        assert torch.equal(result,x@weight)
    assert [row[0] for row in observed] == [0,1024*12]
    assert observed[0][1] is workspace and observed[1][1] is not workspace
    assert marlin.apply_gptq_marlin_linear is apply and marlin.ops.marlin_gemm is operation
    assert stats['restored'] and stats['paired_logical_calls'] == 1 and stats['original1024_physical_calls'] == 2


@pytest.mark.parametrize('tokens',[2048,32212])
def test_complete_natural_document_forward_and_input_gradient_match_original_tiles(tokens):
    generator = torch.Generator().manual_seed(29)
    gate,up,down = [torch.randn(shape,generator=generator,dtype=torch.bfloat16)*.1
        for shape in [(8,4),(8,4),(4,8)]]
    class Projection:
        def __init__(self,weight):
            self.weight = weight
            self._actor_native_marlin_spec = dict(path='CPU_owned_weights',group_stems=('gate','up'),group_shape=(43008,5376))
        def __call__(self,x):return x@self.weight.T
    module = SimpleNamespace(gate_proj=Projection(gate),up_proj=Projection(up),
        down_proj=Projection(down),act_fn=lambda x:torch.nn.functional.gelu(x,approximate='tanh'))
    def single(x):return module.down_proj(module.act_fn(module.gate_proj(x))*module.up_proj(x))
    def original(x):return torch.cat([single(part) for part in x.split(1024,dim=-2)],dim=-2)
    x = torch.randn((1,tokens,4),generator=generator,dtype=torch.bfloat16).requires_grad_()
    incoming = torch.randn(x.shape,generator=generator,dtype=torch.bfloat16)
    reference = original(x)
    expected, = torch.autograd.grad(reference,x,incoming)
    groups = []
    active = [False]
    def begin(group,part):
        assert not active[0] and part.shape[-2] == 2048
        active[0] = True
        groups.append(part.shape[-2])
    def end(**kwargs):
        assert active[0]
        active[0] = False
    stats = dict(warm_forward_calls_checked=0,warm_forward_elements_checked=0,paired_forward_calls=0)
    result = candidate.forward(torch,module,x,original,begin,end,stats,True)
    actual, = torch.autograd.grad(result,x,incoming)
    assert torch.equal(result,reference) and torch.equal(actual,expected)
    assert groups == [2048]*(tokens//2048) and not active[0]
    assert stats['paired_forward_calls'] == stats['warm_forward_calls_checked'] == tokens//2048


def test_nested_reuse_changes_only_capacity_and_input_row_bound():
    scope = candidate.reuse_helper()
    assert scope.__wrapped__.__globals__['CAP'] == 88080384
    nested = next(value for value in scope.__wrapped__.__code__.co_consts if getattr(value,'co_name',None) == 'forward')
    assert 2048 in nested.co_consts and 1024 not in nested.co_consts


def test_activation_product_checkpoint_keeps_exact_gradients_and_saves_only_inputs():
    from torch.utils.checkpoint import checkpoint
    generator = torch.Generator().manual_seed(31)
    gate,up,incoming = [torch.randn((1,2048,12),generator=generator,dtype=torch.bfloat16)
        for _ in range(3)]
    gate.requires_grad_();up.requires_grad_()
    def product(g,u):return torch.nn.functional.gelu(g,approximate='tanh')*u
    original = product(gate,up)
    expected = torch.autograd.grad(original,(gate,up),incoming)
    saved = []
    def pack(value):
        saved.append(value)
        return value
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda value:value):
        result = checkpoint(product,gate,up,use_reentrant=False,preserve_rng_state=False)
    actual = torch.autograd.grad(result,(gate,up),incoming)
    assert torch.equal(result,original) and all(torch.equal(a,b) for a,b in zip(actual,expected))
    assert [value for value in saved if value.numel()] == [gate,up]
    assert sum(value.numel()*value.element_size() for value in saved) == 2*gate.numel()*gate.element_size()


def test_model_scope_enters_after_original_and_restores_on_error(monkeypatch):
    from contextlib import contextmanager
    from benchmarks.training_perf import large_sft_paired_mlp_run as run
    events = []
    @contextmanager
    def original(*args,**kwargs):
        assert kwargs['enabled']
        events.append('original_enter')
        try:yield dict(retained_original_1024_tile_graphs=True)
        finally:events.append('original_exit')
    @contextmanager
    def paired(*args):
        assert events[-1] == 'original_enter'
        events.append('paired_enter')
        try:yield
        finally:events.append('paired_exit')
    monkeypatch.setattr(candidate.group1,'mlp_binding',original)
    monkeypatch.setattr(candidate,'binding',paired)
    weights = SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(device=SimpleNamespace(index=2))))
    with pytest.raises(RuntimeError,match='retained failure'):
        with run.scoped_binding({}):
            with candidate.group1.mlp_binding(None,torch,weights,enabled=True) as stats:
                assert not stats['retained_original_1024_tile_graphs']
                assert stats['physical_forward_GEMM_rows'] == 1024 and stats['MLP_VJP_full_rows'] == 2048
                raise RuntimeError('retained failure')
    assert candidate.group1.mlp_binding is original
    assert events == ['original_enter','paired_enter','paired_exit','original_exit']
