import pytest
from benchmarks.training_perf import large_sft_joined_pack1024_attention as sibling


def test_exact_global_only_geometry_inverse():
    changed=sibling.source()
    assert changed.replace(sibling.AFTER,sibling.BEFORE,1)==sibling.packed.source()
    namespace={};exec(compile(changed,'<pack1024_cpu>', 'exec'),namespace)
    original={};exec(compile(sibling.packed.source(),'<pack512_cpu>', 'exec'),original)
    assert namespace['blocks'](32212,None)[0]==(0,1024,0)
    assert namespace['blocks'](32212,None)[-1]==(31744,32212,0)
    assert namespace['blocks'](32212,1024)==original['blocks'](32212,1024)
    with pytest.raises(ValueError):sibling.create(None)


def test_nested_factory_injects_1024_and_probability_kernel_without_GPU(monkeypatch):
    original=sibling.inspect.getsource
    fake='''def create(torch, *, enabled=False):
    module = ModuleType("test_factory")
    module.__package__ = __package__
    return SimpleNamespace(candidate_arithmetic="test", observed_source=source(), module=module)
'''
    def factory_source(function):
        return fake if function is sibling.packed.joined.create else original(function)
    monkeypatch.setattr(sibling.inspect,'getsource',factory_source)
    result=sibling.create(None,enabled=True)
    assert 'tile = 1024 if window is None else 1024' in result.observed_source
    assert result.module._probability_pack is not None
    assert result.probability_pack_ledger==dict(launches=0,elements=0)
