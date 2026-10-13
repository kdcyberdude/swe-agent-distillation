"""CPU geometry and factory wiring proof; no GPU fit or numerical claim."""
from types import ModuleType,SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_hybrid_fused1024_attention as sibling


def test_single_geometry_seam_inverse_and_workspace():
    changed=sibling.source()
    assert changed.count(sibling.AFTER)==1
    assert changed.replace(sibling.AFTER,sibling.BEFORE,1)==sibling.previous.source()
    namespace=ModuleType('fused1024_cpu_geometry')
    exec(compile(changed,__file__,'exec'),namespace.__dict__)
    assert namespace.blocks(1025,None)==[(0,1024,0),(1024,1025,0)]
    assert namespace.blocks(1924,1024)==[(0,1024,0),(1024,1924,1)]
    assert namespace.blocks(1025,None,True)==[(1024,1025,0),(0,1024,0)]
    assert 1*8*1024*32212*4/2**30 < 1
    assert sibling.LENGTHS==sibling.previous.LENGTHS


def test_factory_wires_new_source_without_mutation(monkeypatch):
    calls=[]
    def backward_create(*args,**kwargs):
        calls.append(('backward',args,kwargs))
        return SimpleNamespace(vjp=lambda *args:'grad',validate='validate',flags=lambda:[True,False,False,False,False],ledger={},packing_ledger={})
    monkeypatch.setattr(sibling,'_backward_create',backward_create)
    setting=SimpleNamespace(fill_uninitialized_memory=True)
    torch=SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    def fw(*args):
        assert not setting.fill_uninitialized_memory
        fused.ledger['fused_forward_calls']+=1
        return 'Y'
    fused=SimpleNamespace(forward=fw,flags=lambda:[True,False,False,False,False],ledger=dict(fused_forward_calls=0),fused_ledger={})
    monkeypatch.setattr(sibling.previous.hybrid.fused,'create',lambda *args,**kwargs:fused)
    previous_callback=sibling.previous._backward_create
    core=sibling.create(torch,enabled=True)
    assert calls and core.vjp('Q','K','V','gO',None)=='grad'
    assert core.forward('Q','K','V',None)=='Y' and setting.fill_uninitialized_memory
    assert 'global query1024' in core.candidate_arithmetic
    assert sibling.previous._backward_create is previous_callback


def test_explicit_admission():
    with pytest.raises(ValueError,match='admission'):sibling.create(None)
