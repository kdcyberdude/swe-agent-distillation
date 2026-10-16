import importlib.util
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint
p=Path(__file__).with_name('research')/'small_sft50_stream_cache.py';s=importlib.util.spec_from_file_location('stream_cache_test',p);cache=importlib.util.module_from_spec(s);s.loader.exec_module(cache)
calls=[]
def primal(query,key,value):
    calls.append(1)
    return query.sin()+key*value,query.square()
op=torch.library.custom_op('small_sft::global_stream_forward',primal,mutates_args=(),schema='(Tensor query, Tensor key, Tensor value) -> (Tensor, Tensor)')
class Operation(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v):
        y,lse=op(q,k,v);ctx.save_for_backward(q,k,v,y,lse);return y
    @staticmethod
    def backward(ctx,g):
        q,k,v,y,lse=ctx.saved_tensors
        return g*q.cos(),g*v,g*k

def test_primal_executes_once_with_exact_output_and_all_input_vjps():
    torch.manual_seed(50)
    q,k,v=[torch.randn(7,5).T.requires_grad_() for _ in range(3)]
    g=torch.randn_like(q);reference=q.sin()+k*v;expected=torch.autograd.grad(reference,(q,k,v),g)
    stats=dict(max_output_bytes=2**20,cached_output_bytes=0,peak_cached_output_bytes=0,saved_output_bytes_total=0,cached_forward_calls=0,reused_forward_calls=0)
    layer=dict(cached_forward_calls=0,reused_forward_calls=0);calls.clear()
    y=checkpoint(Operation.apply,q,k,v,use_reentrant=False,context_fn=cache._context_factory(torch,stats,layer))
    actual=torch.autograd.grad(y,(q,k,v),g)
    assert torch.equal(y,reference) and all(torch.equal(a,b) for a,b in zip(actual,expected))
    assert len(calls)==1 and stats['cached_forward_calls']==stats['reused_forward_calls']==1
    assert stats['cached_output_bytes']==0 and layer==dict(cached_forward_calls=1,reused_forward_calls=1)
    assert stats['saved_output_bytes_total']==stats['peak_cached_output_bytes']>0

def test_cache_bound_still_enforced():
    q,k,v=[torch.randn(5,7).requires_grad_() for _ in range(3)]
    stats=dict(max_output_bytes=1,cached_output_bytes=0,peak_cached_output_bytes=0,saved_output_bytes_total=0,cached_forward_calls=0,reused_forward_calls=0)
    import pytest
    with pytest.raises(RuntimeError,match='exceeds'):
        checkpoint(Operation.apply,q,k,v,use_reentrant=False,context_fn=cache._context_factory(torch,stats,dict(cached_forward_calls=0,reused_forward_calls=0)))
