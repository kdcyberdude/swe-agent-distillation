from types import SimpleNamespace
import weakref

from benchmarks.training_perf import large_sft_high_critical_profile as m


def test_only_selected_ranks_are_wrapped_and_reset_releases_replaced_high_frames(monkeypatch):
    calls=[]
    class Event:
        def __init__(self,**kwargs):pass
        def record(self):pass
        def query(self):return True
        def elapsed_time(self,other):return 1.
    class Frame:
        high_only_PDS_backend='sft_single_BF16_high_PDS'
        def forward(self,*args):return args
        def backward(self,*args):return args
    def initialize(self,rank):
        self.torch=SimpleNamespace(cuda=SimpleNamespace(current_device=lambda:rank,Event=Event))
        self.profile_visit=0
        self.layers=[SimpleNamespace(index=41,frame=Frame(),forward=lambda *a:a,backward=lambda *a:a)]
    def reset(self,*args):
        assert not self.frame_restores
        self.layers[0].frame=Frame();self.profile_visit+=1;calls.append(args)
    monkeypatch.setattr(m.parent.Stage,'__init__',initialize)
    monkeypatch.setattr(m.parent.Stage,'reset',reset)
    for rank in range(6):
        stage=m.Stage(rank);frame=stage.layers[0].frame;reference=weakref.ref(frame)
        assert len(stage.frame_restores)==(2 if rank in m.RANKS else 0)
        assert frame.high_only_PDS_backend=='sft_single_BF16_high_PDS'
        stage.reset(32101,object());del frame
        assert reference() is None
        stage.profile_visit=8
        stage.layers[0].forward('input',1024);stage.layers[0].frame.backward('incoming',1024)
        rows=stage.collect_decoders(1)
        assert [(r['layer'],r['kind'],r['phase'],r['document']) for r in rows]==(
            [(41,'decoder','forward',2),(41,'attention_frame','backward',2)] if rank in m.RANKS else [])
        stage.restore_frames()
    assert len(calls)==6


def test_original_high_only_worker_update_and_cache_binding_are_preserved():
    assert m._worker.__code__ is m.parent._worker.__code__
    assert m._worker.__globals__['layers'].Stage is m.Stage
    assert m._worker.__globals__['_record_stage_profile'] is m.record_profile
    assert m.rank_main.__code__ is m.parent.rank_main.__code__ and m.rank_main.__globals__['_worker'] is m._worker
    assert m._main.__globals__['rank_main'] is m.rank_main
    assert m._main.__globals__['validate_plan'] is m.parent.validate_plan
    assert m.Stage.replace_global_frames is m.parent.Stage.replace_global_frames
    assert m.Stage.finish is m.parent.Stage.finish
    assert m.RANKS==(0,3,4)
