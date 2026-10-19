"""Ragged rows, strides, checkpoint gradients and unchanged dimension routing."""
import inspect
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from benchmarks.training_perf import small_sft_rmsnorm_warp_rows as candidate


@pytest.mark.parametrize('tokens',(7,65))
@pytest.mark.parametrize('scaled',(False,True))
@pytest.mark.parametrize('checkpointed',(False,True))
def test_actual_row_graph_and_launch_contract(monkeypatch,tokens,scaled,checkpointed):
    row = candidate.row_module()
    launches = []
    class Kernel:
        def __init__(self,direction):self.direction=direction
        def __getitem__(self,grid):
            def execute(*args,**kwargs):
                assert kwargs==dict(num_warps=4,enable_fp_fusion=False)
                if self.direction=='forward':
                    x,w,y,s,r,h,t,d,xb,xh,xt,scale,eps,block,rows,total=args
                    assert (xb,xh,xt)==x.stride()[:3]
                    values=x.float();ss=values.square().mean(-1,keepdim=True)+eps;rr=ss.pow(-.5)
                    out=values*rr
                    if scale:out=out*w.float()
                    y.copy_(out.reshape_as(y).to(y.dtype));s.copy_(ss.reshape(-1));r.copy_(rr.reshape(-1))
                else:
                    g,x,w,s,r,dx,h,t,d,xb,xh,xt,gb,gh,gt,gd,scale,block,rows,total=args
                    assert (xb,xh,xt)==x.stride()[:3] and (gb,gh,gt,gd)==g.stride()
                    values=x.float();incoming=g.float()*w.float() if scale else g.float()
                    ds=(incoming*values).sum(-1,keepdim=True)*(-.5)*s.reshape(x.shape[:-1]+(1,)).pow(-1.5)
                    out=incoming*r.reshape(x.shape[:-1]+(1,))+(ds/d*2)*values
                    dx.copy_(out.reshape_as(dx).to(dx.dtype))
                assert d==1536 and rows==4 and block==2048 and total==x.numel()//d
                assert grid==((total+3)//4,)
                launches.append(self.direction)
            return execute
    row.kernels=lambda:(Kernel('forward'),Kernel('backward'))
    monkeypatch.setattr(candidate,'row_module',lambda:row)
    operation=candidate.create(torch,enabled=True)
    norm=inspect.getclosurevars(operation).nonlocals['row_norm']
    graph=inspect.getclosurevars(norm).nonlocals['RMS']
    torch.manual_seed(871)
    represented=torch.randn(1,tokens,3,1536).bfloat16().transpose(1,2)
    weight=torch.randn(1536).bfloat16() if scaled else None
    gradient=torch.randn(1,tokens,3,1536).bfloat16().transpose(1,2)
    outputs=[]
    for changed in (False,True):
        inputs=represented.detach().requires_grad_()
        def compute(x):
            if changed:return graph.apply(x,weight,1e-6)
            y=x.float()*(x.float().square().mean(-1,keepdim=True)+1e-6).pow(-.5)
            return (y*weight.float() if scaled else y).bfloat16()
        y=checkpoint(compute,inputs,use_reentrant=False) if checkpointed else compute(inputs)
        y.backward(gradient);outputs.append((y.detach(),inputs.grad))
    torch.testing.assert_close(outputs[0][0],outputs[1][0],rtol=0,atol=0)
    torch.testing.assert_close(outputs[0][1],outputs[1][1],rtol=.01,atol=.001)
    assert weight is None or weight.grad is None
    assert 'forward' in launches and 'backward' in launches and not torch.cuda.is_initialized()


@pytest.mark.parametrize('dimension',(256,512,1536))
def test_only_D1536_dispatch_changes(monkeypatch,dimension):
    original=lambda *args:'original'
    changed=lambda *args:'rows'
    monkeypatch.setattr(candidate.current,'create',lambda *args,**kwargs:original)
    monkeypatch.setattr(candidate,'row_module',lambda:SimpleNamespace(create=lambda *args,**kwargs:changed))
    operation=candidate.create(torch,enabled=True)
    assert operation(SimpleNamespace(shape=(1,7,dimension)),None,1e-6)==('rows' if dimension==1536 else 'original')


def test_source_inverse_and_explicit_layout():
    source=candidate.kernel_source()
    assert source.count('gl.BlockedLayout([1,4],[1,32],[4,1],[1,0])')==2
    assert source.count('libdevice.pow(s,-1.5)')==1
    assert not torch.cuda.is_initialized()


def test_requires_explicit_admission():
    with pytest.raises(ValueError,match='Explicit'):candidate.create(None)
