import pytest
from benchmarks.training_perf import large_sft_joined_pack_attention as packed
from test_large_sft_joined_attention import CPU, cpu_module


def test_whole_source_inverse_and_lazy_admission():
    source=packed.source()
    for before,after in reversed(packed.SEAMS): source=source.replace(after,before,1)
    assert source==packed.joined.source()
    with pytest.raises(ValueError): packed.create(None)


def test_probability_kernel_contract(monkeypatch):
    torch=pytest.importorskip('torch');calls=[]
    class Kernel:
        def __getitem__(self,grid):
            def execute(value,high,low,n,**kwargs):
                calls.append((grid,n,kwargs))
                high.copy_(value.bfloat16());low.copy_((value-high.float()).bfloat16())
            return execute
    monkeypatch.setattr(packed,'bind_kernel',lambda:Kernel())
    value=torch.tensor([0.,.1,-.2,1.00390625,0.00000001]).repeat(3).reshape(3,5)
    high,low=packed.probability_pack(torch,value)
    assert torch.equal(high,value.bfloat16())
    assert torch.equal(low,(value-high.float()).bfloat16())
    assert calls==[((1,),15,dict(BLOCK=256,num_warps=4,enable_fp_fusion=False,enable_reflect_ftz=False))]
    with pytest.raises(ValueError): packed.probability_pack(torch,value.T)
    assert 'sub.rn.f32' in packed.KERNEL_SOURCE and 'fp_downcast_rounding="rtne"' in packed.KERNEL_SOURCE
    assert 'N:tl.constexpr' not in packed.KERNEL_SOURCE
    assert 'N,BLOCK:tl.constexpr' in packed.KERNEL_SOURCE


@pytest.mark.parametrize('window,kv,groups',[(4,5,2),(None,3,8)])
@pytest.mark.parametrize('sparse',[False,True])
def test_packing_sibling_matches_frozen_joined_math_and_FP64(window,kv,groups,sparse):
    torch=pytest.importorskip('torch');torch.set_num_threads(1);rng=torch.Generator().manual_seed(114)
    q,k,v=(torch.randn(1,h,11,8,generator=rng).mul(.2).bfloat16() for h in (kv*groups,kv,kv))
    go=torch.randn(1,11,kv*groups,8,generator=rng).bfloat16()
    if sparse:go[:,:-3]=0
    control=cpu_module(torch);candidate=cpu_module(torch);blocks=candidate.blocks
    exec(compile(packed.source(),'<packed_cpu>', 'exec'),candidate.__dict__);candidate.blocks=blocks
    candidate._probability_pack=lambda t,x:(x.bfloat16(),(x-x.bfloat16().float()).bfloat16())
    cpu=CPU(torch)
    for incoming in (go,torch.zeros_like(go)):
        expected=control._compute(cpu,q,k,v,window,incoming)
        actual=candidate._compute(cpu,q,k,v,window,incoming)
        assert all(torch.equal(a,b) for a,b in zip(actual,expected))
        assert not actual[0][:,:,0].count_nonzero()
    qr,kr,vr=(x.double().requires_grad_() for x in (q,k,v));positions=torch.arange(11)
    mask=positions[None,:]<=positions[:,None]
    if window is not None:mask &= positions[None,:]>positions[:,None]-window
    ideal=((qr@kr.repeat_interleave(groups,1).transpose(-1,-2)).masked_fill(~mask,-torch.inf).softmax(-1)@vr.repeat_interleave(groups,1)).transpose(1,2)
    refs=torch.autograd.grad(ideal,(qr,kr,vr),go.double())
    actual=candidate._compute(cpu,q,k,v,window,go)
    assert all((a.double()-b).norm()/b.norm()<.02 for a,b in zip(actual,refs))
