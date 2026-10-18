from types import SimpleNamespace
import pytest

from benchmarks.training_perf import large_sft_connection_stage_probe as probe


def test_packet_observer_preserves_arguments_identity_and_inherited_methods():
    calls=[];value=object()
    class Event:
        def __init__(self,**kwargs):assert kwargs==dict(enable_timing=True)
        def record(self):calls.append('event')
    torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    memory=SimpleNamespace(ACTIVE=SimpleNamespace(execution=SimpleNamespace(repetition=1)))
    class Base:
        def forward(self,*args,**kwargs):calls.append((args,kwargs));return value
        def backward(self,*args,**kwargs):calls.append((args,kwargs));return value
    class Stage(Base):pass
    stage=Stage();stage.layers=[SimpleNamespace(values=SimpleNamespace(document=2))]
    with probe.packet_profile(torch,Stage,memory) as samples:
        assert stage.forward(value,1024,key=value) is value
        assert stage.backward(1024,value,[]) is value
    assert 'forward' not in vars(Stage) and 'backward' not in vars(Stage)
    assert [(s['repetition'],s['document'],s['phase'],s['start']) for s in samples]==[(1,2,'forward',1024),(1,2,'backward',1024)]
    assert calls[1]==((value,1024),dict(key=value)) and calls[4]==((1024,value,[]),{})


def test_exception_restores_existing_methods_and_settings_keep_resource_bounds():
    class Event:
        def __init__(self,**kwargs):pass
        def record(self):pass
    class Stage:
        def forward(self,*args):raise RuntimeError('original failure')
        def backward(self,*args):pass
    original=Stage.forward
    with pytest.raises(RuntimeError,match='original failure'):
        with probe.packet_profile(SimpleNamespace(cuda=SimpleNamespace(Event=Event)),Stage,None):Stage().forward(None,0)
    assert Stage.forward is original
    plan=dict(connections=8,physical_gpu=3,worker_seconds=600,host_bound_GiB=64)
    assert probe.validate_settings(plan) is plan
    for field,value in (('connections',1),('physical_gpu',6),('worker_seconds',601),('host_bound_GiB',65)):
        with pytest.raises(AssertionError):probe.validate_settings({**plan,field:value})
