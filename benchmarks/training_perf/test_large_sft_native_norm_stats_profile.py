from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_native_norm_stats_profile as candidate


def test_profile_changes_are_scoped_and_restore_on_failure():
    original=(candidate.paired_run.scoped_binding,candidate.events.phase_scope,
        candidate.score.make_run,candidate.norm_provider({'norm_native_reductions':False}).binding)
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped({'norm_native_reductions':False}):
            assert candidate.score.make_run.__globals__['factory'] is candidate.factory
            raise RuntimeError('retained failure')
    assert (candidate.paired_run.scoped_binding,candidate.events.phase_scope,
        candidate.score.make_run,candidate.norm_provider({'norm_native_reductions':False}).binding)==original


def test_provider_matches_actual_activation_factory_branch():
    import inspect
    source=inspect.getsource(candidate.parent.paired.group1.group2.parent.make_run)
    assert "parent.native_norms if plan['norm_native_reductions'] else parent.optimized.norms" in source
    assert candidate.norm_provider({'norm_native_reductions':False}) is candidate.mfu.optimized.norms
    assert candidate.norm_provider({'norm_native_reductions':True}) is candidate.mfu.native_norms


def test_factory_times_final_core_and_keeps_return_value(monkeypatch):
    calls=[]
    def operation(*args,**kwargs):calls.append('operation');return 'same result'
    monkeypatch.setattr(candidate.score,'factory',lambda plan:SimpleNamespace(
        create=lambda *args,**kwargs:SimpleNamespace(forward=operation,vjp=operation)))
    @contextmanager
    def region(label):calls.append(label);yield
    monkeypatch.setattr(candidate.events,'ACTIVE_TIMER',SimpleNamespace(region=region))
    core=candidate.factory({}).create(None,enabled=True)
    assert core.forward(None,None,None,None)=='same result'
    assert core.vjp(None,None,None,None,1024)=='same result'
    assert calls==['attention_core/global/forward','operation','attention_core/local/vjp','operation']


def test_event_read_preserves_final_head_outside_decoder_window():
    timer=candidate.events.events.Timings(SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda:None)),None)
    class Event:
        def elapsed_time(self,other):return 3.
    timer.events=[('norm_VJP/D5376',stage,Event(),Event(),.001) for stage in (None,'backward')]
    rows=timer.read()
    assert {row['stage'] for row in rows}=={None,'backward'}
    assert all(row['calls']==1 and row['stream_seconds']==.003 for row in rows)
