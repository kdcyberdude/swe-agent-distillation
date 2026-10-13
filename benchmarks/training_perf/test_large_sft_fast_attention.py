"""CPU dispatch/lifecycle and exact precision-seam checks; no GPU claim."""
from types import SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_fast_attention as fast


def setup_providers(monkeypatch, fail=False):
    calls=[]
    setting=SimpleNamespace(fill_uninitialized_memory=True)
    torch=SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    flags=lambda:[True,False,False,False,False]
    forward=SimpleNamespace(flags=flags,ledger={'fused_forward_calls':0},fused_ledger={})
    def fw(*args):
        assert not setting.fill_uninitialized_memory
        calls.append(('forward',args))
        if fail:raise RuntimeError('test failure')
        forward.ledger['fused_forward_calls']+=1
        return 'rounded_Y'
    forward.forward=fw
    backward=SimpleNamespace(vjp=lambda *args: calls.append(('vjp',args)) or ('dQ','dK','dV'),
        validate='validator',flags=flags,ledger={},packing_ledger={})
    monkeypatch.setattr(fast.fused,'create',lambda *args,**kwargs:forward)
    monkeypatch.setattr(fast.single,'create',lambda *args,**kwargs:backward)
    return torch,setting,calls


@pytest.mark.parametrize('window',[None,1024])
def test_fast_dispatch_recomputes_backward_without_forward_output(monkeypatch,window):
    torch,setting,calls=setup_providers(monkeypatch)
    core=fast.create(torch,enabled=True)
    assert core.forward('Q','K','V',window)=='rounded_Y'
    assert setting.fill_uninitialized_memory
    assert core.vjp('Q','K','V','gO',window)==('dQ','dK','dV')
    assert calls==[('forward',('Q','K','V',window)),('vjp',('Q','K','V','gO',window))]
    assert core.ledger['local_forward' if window else 'global_forward']==1
    assert core.ledger['fused_forward_calls']==1
    assert core.validate=='validator' and not core.numerical_qualified and not core.training_integration_ready


def test_forward_exception_restores_fill(monkeypatch):
    torch,setting,_=setup_providers(monkeypatch,fail=True)
    with pytest.raises(RuntimeError,match='test failure'):
        fast.create(torch,enabled=True).forward('Q','K','V',1024)
    assert setting.fill_uninitialized_memory


def test_explicit_admission():
    with pytest.raises(ValueError,match='admission'):fast.create(None)


def test_only_existing_single_precision_seams_are_used():
    changed=fast.single.source()
    original=fast.single.BASE.read_text()
    restored=changed
    for before,after in reversed(fast.single.SEAMS):
        assert restored.count(after)==1
        restored=restored.replace(after,before,1)
    assert restored==original
    assert 'delta = (p * dp).sum(-1, keepdim=True)' in changed
    assert fast.LENGTHS==fast.single.LENGTHS
