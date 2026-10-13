"""CPU source geometry/composition proof, not fused CUDA numerical proof."""
from types import ModuleType, SimpleNamespace
import pytest
from benchmarks.training_perf import large_sft_hybrid_fused512_attention as sibling


def test_two_geometry_seams_preserve_fused_dual_source():
    changed = sibling.source()
    for before, after in reversed(sibling.SEAMS):
        assert changed.count(after) == 1
        changed = changed.replace(after, before, 1)
    assert changed == sibling.backward.source()
    module = ModuleType("precise_fused512_geometry")
    exec(compile(sibling.source(), __file__, "exec"), module.__dict__)
    assert module.blocks(513, None) == [(0, 512, 0), (512, 513, 0)]
    assert module.blocks(1924, 1024) == [(0, 1024, 0), (1024, 1924, 1)]
    assert module.blocks(513, None, True) == [(512, 513, 0), (0, 512, 0)]
    assert 1 * 8 * 512 == 2 * 8 * 256
    assert sibling.LENGTHS == sibling.backward.LENGTHS


def test_composition_dispatch_scoped_fill_and_no_shared_mutation(monkeypatch):
    setting = SimpleNamespace(fill_uninitialized_memory=True)
    torch = SimpleNamespace(utils=SimpleNamespace(deterministic=setting))
    flags = lambda: [True, False, False, False, False]
    def fw(*args):
        assert setting.fill_uninitialized_memory is False
        fused.ledger['fused_forward_calls'] += 1
        return 'Y'
    fused = SimpleNamespace(forward=fw, flags=flags, ledger=dict(fused_forward_calls=0), fused_ledger={})
    accurate = SimpleNamespace(vjp=lambda *args: ('dQ','dK','dV'), validate='validate', flags=flags,
        ledger={}, packing_ledger={})
    monkeypatch.setattr(sibling.hybrid.fused,'create',lambda *args,**kwargs:fused)
    monkeypatch.setattr(sibling,'_backward_create',lambda *args,**kwargs:accurate)
    original=sibling.hybrid.accurate
    core=sibling.create(torch,enabled=True)
    assert core.forward('Q','K','V',None)=='Y'
    assert core.vjp('Q','K','V','gO',None)==('dQ','dK','dV')
    assert setting.fill_uninitialized_memory is True
    assert core.validate=='validate' and not core.numerical_qualified
    assert sibling.hybrid.accurate is original


def test_explicit_admission():
    with pytest.raises(ValueError,match='admission'):sibling.create(None)
