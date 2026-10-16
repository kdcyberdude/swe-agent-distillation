"""Reused packed prefixes must preserve every head/query result, including ragged tails."""
from types import FunctionType
import pytest
import torch
from benchmarks.training_perf.test_small_sft_util50_mlp import load
from benchmarks.training_perf.test_small_sft_schedule_binding import FakeTorch


class Kernel:
    def __init__(self,run):self.run=run
    def __getitem__(self,grid):return self.run


@pytest.mark.parametrize('cap',[(8,9),(12,0)])
@pytest.mark.parametrize('candidate',['small_sft_util50_score_workspace.py','small_sft_util50_head_workspace.py','small_sft_util50_head_selected.py'])
def test_reused_prefix_storage_has_no_stale_head_or_query_data(cap,candidate):
    torch.manual_seed(40)
    q,k,v,g,o=[torch.randn(1,17,8,5,dtype=torch.bfloat16)/4 for _ in range(5)]
    lse=torch.randn(1,8,17)
    results=[];allocations=[]
    for provider in ('small_sft_util50_score_tiles.py',candidate):
        fake=FakeTorch(cap);module=load(provider)
        kwargs={'heads':4 if cap[0]==8 else 2}if provider=='small_sft_util50_head_workspace.py'else{}
        module.create(fake,enabled=True,tile=2 if cap[0]==8 else 4,**kwargs)
        original=fake.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
        # Four-query prefixes exercise multiple reuses and a one-query tail.
        code=original.__code__.replace(co_consts=tuple(4 if type(x)is int and x==2048 else x for x in original.__code__.co_consts))
        fn=FunctionType(code,dict(original.__globals__),closure=original.__closure__)
        cells=dict(zip(fn.__code__.co_freevars,[c.cell_contents for c in fn.__closure__]))
        def delta(og,gg,dst,*args,**kwargs):dst.copy_((og.float()*gg.float()).sum(-1).squeeze(0).T)
        cells['parent'].kernels=lambda:(Kernel(delta),)
        def pack(qg,kg,vg,gg,local_lse,d,p,ds,length,rows,end,start,*args,**kwargs):
            qt=qg[:,start:end].transpose(1,2).squeeze(0).float()
            kt=kg[:,:end].transpose(1,2).squeeze(0).float()
            gt=gg[:,start:end].transpose(1,2).squeeze(0).float()
            vt=vg[:,:end].transpose(1,2).squeeze(0).float()
            prob=(qt@kt.transpose(-1,-2)-local_lse.squeeze(0)[:,start:end,None]).exp()
            mask=torch.arange(end)[None,:]<=torch.arange(start,end)[:,None]
            prob=prob*mask
            p.copy_(prob);ds.copy_(prob*(gt@vt.transpose(-1,-2)-d[:,start:end,None]))
        fn.__globals__['kernel']=lambda:Kernel(pack)
        fn.__globals__['_accumulate']=lambda t,out,left,right:out.add_(left.float().transpose(-1,-2)@right.float())
        class Recorded:
            def __init__(self):self.shapes=[]
            def __getattr__(self,n):return getattr(torch,n)
            def empty(self,shape,**kw):self.shapes.append(tuple(shape));return torch.empty(shape,**kw)
        recorded=Recorded();results.append(fn(recorded,g,q,k,v,o,lse));allocations.append(recorded.shapes)
    for expected,actual in zip(*results):torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    scratch=[[shape for shape in shapes if len(shape)>=3]for shapes in allocations]
    assert len(scratch[1])==1 and len(scratch[0])==5*(8//(2 if cap[0]==8 else 1))
    heads=(4 if cap[0]==8 else 2)if candidate=='small_sft_util50_head_workspace.py'else((4 if cap[0]==8 else 1)if candidate=='small_sft_util50_head_selected.py'else(2 if cap[0]==8 else 1))
    assert allocations[1][0]==(2,heads,4,17)
