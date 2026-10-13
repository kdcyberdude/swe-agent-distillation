"""CPU geometry/dispatch/ideal-gradient checks; not CUDA qualification."""
from types import ModuleType,SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_joined_pack256_attention as packed
from benchmarks.training_perf import large_sft_fused_fp16_forward256_attention as combined


def test_query256_exact_seam_inverse_and_partial_tiles():
    changed=packed.source()
    assert changed.count(packed.AFTER)==1
    assert changed.replace(packed.AFTER,packed.BEFORE,1)==packed.packed.source()
    module=ModuleType('pack256_geometry')
    exec(compile(changed,__file__,'exec'),module.__dict__)
    assert module.blocks(513,None)==[(0,256,0),(256,512,0),(512,513,0)]
    assert module.blocks(1924,1024)==[(0,1024,0),(1024,1924,1)]
    assert module.blocks(513,None,True)==list(reversed(module.blocks(513,None)))
    assert packed.LENGTHS==combined.LENGTHS


@pytest.mark.parametrize('window,dimension,kv,groups',[(1024,256,16,2),(None,512,4,8)])
def test_frozen_forward_cast_and_query256_backward_dispatch(monkeypatch,window,dimension,kv,groups):
    torch=pytest.importorskip('torch');length=13
    q=torch.zeros(1,32,length,dimension,dtype=torch.bfloat16)
    k=torch.zeros(1,kv,length,dimension,dtype=torch.bfloat16)
    v=torch.randn(1,kv,length,dimension).bfloat16()
    calls=[]
    def validate(*args,**kwargs):return length,dimension,groups
    core=SimpleNamespace(validate=validate,flags=lambda:[True,False,False,False,False],
        vjp=lambda *args:('dQ','dK','dV'),ledger=dict(local_forward=0,global_forward=0,fused_forward_calls=0))
    monkeypatch.setattr(combined.backward,'create',lambda *args,**kwargs:core)
    def operation(_torch,qq,kk,vv):
        assert qq.dtype==kk.dtype==vv.dtype==torch.float16
        calls.append((qq.shape[1],kk.shape[1]))
        return vv.repeat_interleave(qq.shape[1]//kk.shape[1],1).transpose(1,2)
    monkeypatch.setattr(combined.forward.fused,'_flash',operation)
    monkeypatch.setattr(combined.forward.fused,'_efficient',operation)
    original_backward=combined.forward.backward
    initial=torch.utils.deterministic.fill_uninitialized_memory
    provider=combined.create(torch,enabled=True)
    result=provider.forward(q,k,v,window)
    assert result.shape==(1,length,32,dimension) and result.dtype==torch.bfloat16
    assert torch.equal(result,v.to(torch.float16).to(torch.bfloat16).repeat_interleave(groups,1).transpose(1,2))
    assert calls==([(32,16)] if window is not None else [(8,1)]*4)
    assert provider.vjp(q,k,v,result,window)==('dQ','dK','dV')
    assert combined.forward.backward is original_backward
    assert torch.utils.deterministic.fill_uninitialized_memory==initial
    assert q.dtype==k.dtype==v.dtype==torch.bfloat16
    assert 'global query256' in provider.candidate_arithmetic


def test_partial_global_256_vjp_against_fp64_ideal():
    torch=pytest.importorskip('torch');torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(76)
    q=(torch.randn(1,8,513,4,generator=generator)*.2).bfloat16()
    k=(torch.randn(1,1,513,4,generator=generator)*.2).bfloat16()
    v=torch.randn(1,1,513,4,generator=generator).bfloat16()
    go=torch.randn(1,513,8,4,generator=generator).bfloat16()
    module=ModuleType('pack256_cpu_math')
    exec(compile(packed.source(),__file__,'exec'),module.__dict__)
    def probability_pack(_torch,value):
        high=value.bfloat16();return high,(value-high.float()).bfloat16()
    def ds_pack(_torch,p,dp,delta,first,ledger):
        ds=p*(dp-delta)
        if first:ds[:,:,0].zero_()
        return probability_pack(_torch,ds)
    module._probability_pack=probability_pack;module._fused_pack=ds_pack
    class CPU:
        def __getattr__(self,name):return getattr(torch,name)
        def bmm(self,a,b,*,out_dtype):
            assert a.dtype==b.dtype==torch.bfloat16 and out_dtype==torch.float32
            return torch.bmm(a.float(),b.float())
    actual=module._compute(CPU(),q,k,v,None,go)
    qr,kr,vr=(x.double().requires_grad_() for x in (q,k,v))
    logits=qr@kr.repeat_interleave(8,1).transpose(-1,-2)
    mask=torch.arange(513)[None,:]<=torch.arange(513)[:,None]
    y=(logits.masked_fill(~mask,-torch.inf).softmax(-1)@vr.repeat_interleave(8,1)).transpose(1,2)
    expected=torch.autograd.grad(y,(qr,kr,vr),go.double())
    for observed,reference in zip(actual,expected):
        assert torch.isfinite(observed).all()
        assert (observed.double()-reference).norm()/reference.norm()<.02
    assert not bool(actual[0][:,:,0].count_nonzero())


def test_explicit_admission():
    with pytest.raises(ValueError,match='admission'):packed.create(None)
    with pytest.raises(ValueError,match='admission'):combined.create(None)
