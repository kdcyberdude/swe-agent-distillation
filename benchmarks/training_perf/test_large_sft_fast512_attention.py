"""CPU geometry and partial-tile math checks; no CUDA qualification."""
from types import ModuleType, SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fast512_attention as sibling


def test_two_geometry_seams_inverse_and_plane_bound():
    changed = sibling.source()
    for before, after in reversed(sibling.SEAMS):
        assert changed.count(after) == 1
        changed = changed.replace(after, before, 1)
    assert changed == sibling.single.source()
    module = ModuleType("fast512_geometry")
    exec(compile(sibling.source(), __file__, "exec"), module.__dict__)
    assert module.blocks(1924, None)[0] == (0, 512, 0)
    assert module.blocks(1924, 1024)[0] == (0, 1024, 0)
    assert module.blocks(513, None) == [(0, 512, 0), (512, 513, 0)]
    assert 1 * 8 * 512 == 2 * 8 * 256
    assert sibling.LENGTHS == sibling.single.LENGTHS


def test_private_composition_preserves_forward_and_dispatch(monkeypatch):
    calls = []
    def fw(*args):
        calls.append("forward")
        fused.ledger['fused_forward_calls'] += 1
        return "Y"
    fused = SimpleNamespace(forward=fw, flags=lambda:[True,False,False,False,False],
        ledger=dict(fused_forward_calls=0), fused_ledger={})
    accurate = SimpleNamespace(vjp=lambda *args: ("dQ","dK","dV"), validate="validator",
        flags=fused.flags, ledger={}, packing_ledger={})
    monkeypatch.setattr(sibling.fast.fused, "create", lambda *args,**kwargs:fused)
    monkeypatch.setattr(sibling, "_backward_create", lambda *args,**kwargs:accurate)
    setting=SimpleNamespace(fill_uninitialized_memory=True)
    fake=SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    original=sibling.fast.single
    core=sibling.create(fake,enabled=True)
    assert core.forward("Q","K","V",None)=="Y"
    assert core.vjp("Q","K","V","gO",None)==("dQ","dK","dV")
    assert core.validate=="validator" and setting.fill_uninitialized_memory is True
    assert sibling.fast.single is original


def test_partial_global_tile_against_fp32_ideal():
    torch=pytest.importorskip("torch")
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(65)
    q=(torch.randn(1,8,513,2,generator=generator)*.2).bfloat16()
    k=(torch.randn(1,1,513,2,generator=generator)*.2).bfloat16()
    v=torch.randn(1,1,513,2,generator=generator).bfloat16()
    go=torch.randn(1,513,8,2,generator=generator).bfloat16()
    class CPU:
        def __getattr__(self,name):return getattr(torch,name)
        def bmm(self,a,b,*,out_dtype):
            assert a.dtype==b.dtype==torch.bfloat16 and out_dtype==torch.float32
            return torch.bmm(a.float(),b.float())
    module=ModuleType("fast512_math")
    exec(compile(sibling.source(),__file__,"exec"),module.__dict__)
    actual=module._compute(CPU(),q,k,v,None,go)
    qr,kr,vr=(x.float().requires_grad_() for x in (q,k,v))
    logits=qr@kr.repeat_interleave(8,1).transpose(-1,-2)
    mask=torch.arange(513)[None,:]<=torch.arange(513)[:,None]
    y=(logits.masked_fill(~mask,-torch.inf).softmax(-1)@vr.repeat_interleave(8,1)).transpose(1,2)
    ideal=torch.autograd.grad(y,(qr,kr,vr),go.float())
    for observed,reference in zip(actual,ideal):
        assert (observed.float()-reference).norm()/reference.norm()<.02
    assert not bool(actual[0][:,:,0].count_nonzero())


def test_explicit_admission():
    with pytest.raises(ValueError,match="admission"):sibling.create(None)
