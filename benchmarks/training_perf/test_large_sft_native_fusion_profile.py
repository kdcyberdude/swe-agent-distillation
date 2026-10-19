from contextlib import contextmanager
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_native_fusion_profile as profile


def test_core_regions_resolve_active_objective_at_call_time(monkeypatch):
    calls = []
    @contextmanager
    def region(label):
        calls.append(label)
        yield
    forward = lambda *args:args
    core = profile.wrap_core(SimpleNamespace(forward=forward,vjp=forward))
    assert core.forward(1,2,3,None) == (1,2,3,None)
    assert calls == []
    monkeypatch.setattr(profile,'ACTIVE',SimpleNamespace(region=region))
    assert core.vjp(1,2,3,4,1024) == (1,2,3,4,1024)
    assert core.forward(1,2,3,None) == (1,2,3,None)
    assert calls == ['attention_core/local/vjp','attention_core/global/forward']


def test_saved_scope_clones_generator_and_clears_objective_timer(monkeypatch,tmp_path):
    @contextmanager
    def original(*args,**kwargs):
        yield {'original':True}
    @contextmanager
    def scope(policy,weights,output):
        yield Timings(None,weights)
    timer = SimpleNamespace(marker=True)
    monkeypatch.setattr(profile.events,'profile_scope',scope)
    monkeypatch.setattr(profile.events,'Timings',lambda *args:timer)
    monkeypatch.setattr(profile.parent.parent.parent,'saved_provider',
        lambda indices:SimpleNamespace(binding=original))
    monkeypatch.setenv('LARGE_SFT_PHASE_OUTPUT',str(tmp_path))
    provider = profile.saved_provider(tuple(range(60)))
    with provider.binding(None,None,enabled=True) as stats:
        assert stats == {'original':True}
        assert profile.ACTIVE is timer
    assert profile.ACTIVE is None
