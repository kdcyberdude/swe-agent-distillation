from types import ModuleType

import pytest

from benchmarks.training_perf import large_sft_joined_attention as joined


class CPU:
    def __init__(self, torch): self.torch = torch
    def __getattr__(self, name): return getattr(self.torch, name)
    def bmm(self, a, b, *, out_dtype):
        assert a.dtype == b.dtype == self.torch.bfloat16
        assert out_dtype == self.torch.float32
        return self.torch.bmm(a.float(), b.float())


def cpu_module(torch, *, global_batch=1):
    module = ModuleType('joined_cpu')
    source = joined.source()
    if global_batch != 1:
        source = source.replace('    batch_size = 1 if window is None else 4\n',
                                '    batch_size = 2 if window is None else 4\n')
    exec(compile(source, '<joined_cpu_source>', 'exec'), module.__dict__)
    def fused_pack(_torch, p, dp, delta, zero_first, ledger):
        ds = p * (dp - delta)
        if zero_first: ds[:, :, 0].zero_()
        high = ds.bfloat16(); low = (ds-high.float()).bfloat16()
        return high, low
    module._fused_pack = fused_pack
    def blocks(length, window, reverse=False):
        rows=[(s,min(s+4,length),0 if window is None else max(0,s-window+1)) for s in range(0,length,4)]
        return list(reversed(rows)) if reverse else rows
    module.blocks = blocks
    return module


def test_source_inverse_and_exact_admission():
    changed=joined.source()
    for before,after in reversed(joined.SEAMS): changed=changed.replace(after,before,1)
    assert changed == joined.fused_pack.source()
    with pytest.raises(ValueError): joined.create(None)


@pytest.mark.parametrize('window,kv,groups,batch', [(4,5,2,1),(None,3,8,1),(None,3,8,2)])
@pytest.mark.parametrize('sparse', [False,True])
def test_dual_joined_full_FP64_gradients_partial_tiles_and_KV(window,kv,groups,batch,sparse):
    torch=pytest.importorskip('torch'); torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(819)
    length,dim=11,8
    q=(torch.randn(1,kv*groups,length,dim,generator=rng)*.2).bfloat16()
    k=(torch.randn(1,kv,length,dim,generator=rng)*.2).bfloat16()
    v=torch.randn(1,kv,length,dim,generator=rng).bfloat16()
    go=(torch.randn(1,length,kv*groups,dim,generator=rng)*.5).bfloat16()
    if sparse: go[:,:-3]=0
    module=cpu_module(torch,global_batch=batch); cpu=CPU(torch)
    y=module._compute(cpu,q,k,v,window)
    gradients=module._compute(cpu,q,k,v,window,go)
    qr,kr,vr=(x.double().requires_grad_() for x in (q,k,v))
    scores=qr @ kr.repeat_interleave(groups,1).transpose(-1,-2)
    positions=torch.arange(length); mask=positions[None,:]<=positions[:,None]
    if window is not None: mask &= positions[None,:]>positions[:,None]-window
    ideal=(scores.masked_fill(~mask,-torch.inf).softmax(-1) @ vr.repeat_interleave(groups,1)).transpose(1,2)
    expected=torch.autograd.grad(ideal,(qr,kr,vr),go.double())
    for actual,ref,limit in zip((y,*gradients),(ideal,*expected),(.01,.02,.02,.02)):
        assert torch.isfinite(actual).all()
        assert (actual.double()-ref).norm()/ref.norm() < limit
    assert not gradients[0][:,:,0].count_nonzero()
    zero=module._compute(cpu,q,k,v,window,torch.zeros_like(go))
    assert all(not x.count_nonzero() for x in zero)


@pytest.mark.parametrize('window,kv,groups', [(1024,5,2),(None,3,8)])
def test_nonzero_singleton(window,kv,groups):
    torch=pytest.importorskip('torch');rng=torch.Generator().manual_seed(55)
    q,k,v=(torch.randn(1,h,1,8,generator=rng).bfloat16() for h in (kv*groups,kv,kv))
    go=torch.randn(1,1,kv*groups,8,generator=rng).bfloat16()
    assert go.count_nonzero()
    module=cpu_module(torch);cpu=CPU(torch)
    y=module._compute(cpu,q,k,v,window);dq,dk,dv=module._compute(cpu,q,k,v,window,go)
    assert torch.equal(y,v.repeat_interleave(groups,1).transpose(1,2))
    assert not dq.count_nonzero() and not dk.count_nonzero()
    expected=go.float().reshape(1,1,kv,groups,8).sum(3).transpose(1,2).bfloat16()
    assert torch.equal(dv,expected)
