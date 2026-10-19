from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_paired_mlp_profile as candidate


def test_profile_enters_after_MLP_scope_skips_warm_and_restores_on_failure(monkeypatch):
    events = []
    @contextmanager
    def original(*args,**kwargs):
        events.append('MLP_enter')
        try:yield {}
        finally:events.append('MLP_exit')
    class Timer:
        @contextmanager
        def region(self,label):
            events.append(label)
            yield
        def wrap(self,function,label):
            def wrapped(*args,**kwargs):
                with self.region(label):return function(*args,**kwargs)
            return wrapped
    @contextmanager
    def scope(*args):
        assert events[-1] == 'MLP_enter'
        events.append('profile_enter')
        candidate.events.ACTIVE_TIMER = Timer()
        try:yield
        finally:
            candidate.events.ACTIVE_TIMER = None
            events.append('profile_exit')
    monkeypatch.setattr(candidate.parent.mlp.group1,'mlp_binding',original)
    monkeypatch.setattr(candidate.events,'phase_scope',scope)
    monkeypatch.setattr(candidate.events,'ACTIVE_TIMER',None)
    module = SimpleNamespace(forward=lambda x:x+1)
    owner = SimpleNamespace(decode_weight=lambda x:x)
    weights = SimpleNamespace(backend=SimpleNamespace(owner=owner),begin=lambda phase,start:start,retire=lambda:None)
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=[SimpleNamespace(mlp=module)]))
    functions = weights.begin,weights.retire,owner.decode_weight,module.forward
    with candidate.profile_binding({}):
        with candidate.parent.mlp.group1.mlp_binding(policy,None,weights,enabled=True):
            assert candidate.events.ACTIVE_TIMER is None
        with pytest.raises(RuntimeError,match='retained failure'):
            with candidate.parent.mlp.group1.mlp_binding(policy,None,weights,enabled=True):
                assert weights.begin('backward',59) == 59
                assert module.forward(2) == 3
                raise RuntimeError('retained failure')
        assert (weights.begin,weights.retire,owner.decode_weight,module.forward) == functions
    assert candidate.parent.mlp.group1.mlp_binding is original
    assert events == ['MLP_enter','MLP_exit','MLP_enter','profile_enter',
        'weights_begin/backward','whole_MLP_module','profile_exit','MLP_exit']


def test_provider_wrapper_times_the_final_cached_attention_core(monkeypatch):
    calls = []
    def operation(*args,**kwargs):
        calls.append('operation')
        return 'same_result'
    provider = SimpleNamespace(create=lambda *args,**kwargs:SimpleNamespace(forward=operation,vjp=operation))
    monkeypatch.setattr(candidate.parent.parent,'factory',lambda plan:provider)
    @contextmanager
    def region(label):
        calls.append(label)
        yield
    monkeypatch.setattr(candidate.events,'ACTIVE_TIMER',None)
    core = candidate.factory({}).create(None,enabled=True)
    assert core.forward(None,None,None,None) == 'same_result'
    monkeypatch.setattr(candidate.events,'ACTIVE_TIMER',SimpleNamespace(region=region))
    assert core.vjp(None,None,None,None,1024) == 'same_result'
    assert calls == ['operation','attention_core/local/vjp','operation']
