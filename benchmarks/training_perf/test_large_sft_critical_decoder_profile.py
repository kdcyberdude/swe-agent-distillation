from types import SimpleNamespace
import weakref

from benchmarks.training_perf import large_sft_critical_decoder_profile as module


def test_nested_observer_preserves_arguments_outputs_and_releases_old_frames():
    calls=[]
    class Event:
        def __init__(self,**kwargs):pass
        def record(self):pass
        def query(self):return True
        def elapsed_time(self,other):return 2.
    stage=object.__new__(module.Stage)
    stage.torch=SimpleNamespace(cuda=SimpleNamespace(Event=Event))
    stage.profile_visit=8;stage.decoder_events=[];stage.frame_restores=[]
    value=object()
    def original(*args,**kwargs):calls.append((args,kwargs));return value
    frame=SimpleNamespace(forward=original,backward=original)
    stage.layers=[SimpleNamespace(index=41,frame=frame)]
    stage.wrap_frames()
    assert frame.forward(value,start=1024) is value
    assert frame.backward(value,2048) is value
    assert calls==[((value,),dict(start=1024)),((value,2048),{})]
    rows=stage.collect_decoders(1)
    assert [(r['layer'],r['document'],r['kind'],r['phase']) for r in rows]==[
        (41,2,'attention_frame','forward'),(41,2,'attention_frame','backward')]
    stage.restore_frames()
    assert frame.forward is original and frame.backward is original and not stage.decoder_events

    class Frame:
        def forward(self,*args):pass
        def backward(self,*args):pass
    frame=Frame();reference=weakref.ref(frame)
    stage.layers[0].frame=frame;stage.wrap_frames();stage.restore_frames()
    assert 'forward' not in frame.__dict__ and 'backward' not in frame.__dict__
    stage.layers[0].frame=None;del frame
    assert reference() is None,'Observer must release replaced frame/GPU storage without waiting for cyclic GC'


def test_profile_uses_closed31_stage_and_unchanged_rank_source():
    assert issubclass(module.Stage,module.parent.Stage)
    assert module._worker.__globals__['layers'].Stage is module.Stage
    assert module._worker.__globals__['_record_stage_profile'] is module.record_profile
    assert module._worker.__code__.co_code==module.parent._worker.__code__.co_code
    assert module._main.__globals__['rank_main'] is module.rank_main
    assert module._main.__globals__['validate_plan'] is module.validate_plan
