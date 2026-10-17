from contextlib import nullcontext
import inspect
import textwrap
from types import SimpleNamespace

from benchmarks.training_perf import large_sft_shared_local_stage as module


def test_native_lookahead_methods_keep_all_guards_and_have_exact_source_inverses():
    for name,seams in module.SEAMS.items():
        source=module.method_source(name)
        assert 'host_version' not in source and 'self.values.host.' not in source
        for before,after,count in reversed(seams):
            assert source.count(after)==count;source=source.replace(after,before,count)
        assert source==textwrap.dedent(inspect.getsource(getattr(module.lookahead.Layer,name)))
    assert module.base_layer is module.lookahead.parent.LocalLayer


def test_actual_previous_root_marks_read_only_after_the_copy_enqueue_and_keeps_event_wait():
    calls=[];stream=object();root=SimpleNamespace(numel=lambda:468*5376,record_stream=lambda current:calls.append('record_stream'))
    source=SimpleNamespace(to=lambda *args,**kwargs:(calls.append('to'),root)[1])
    ready=SimpleNamespace(record=lambda value:calls.append('record'))
    current=SimpleNamespace(wait_event=lambda value:calls.append('wait'))
    values=SimpleNamespace(check=lambda start:calls.append('check'),root_source=lambda start:(calls.append('root_source'),source)[1],
        root_read_enqueued=lambda start:calls.append('read_enqueued'),device='device',stream=stream)
    cuda=SimpleNamespace(stream=lambda value:nullcontext(),Event=lambda:ready,current_stream=lambda device:current)
    layer=SimpleNamespace(values=values,torch=SimpleNamespace(cuda=cuda),extra_events=[],extra_root_bytes=0)
    assert module.LocalLayer.previous_root(layer,31744) is root
    assert calls==['check','root_source','to','read_enqueued','record','wait','record_stream']
    assert layer.extra_events==[ready] and layer.extra_root_bytes==468*5376*2


def test_real_constructor_chain_injects_shared_cache_before_allocation_and_replaces_unused_stream(monkeypatch):
    common=object();seen=[]
    pool=SimpleNamespace(copy_stream=common)
    def raw(self,torch,policy,index,native,total,positions,*,GPU_MLP=False):
        self.values=values.Cache(torch,'device','old_unused_stream',GPU_MLP=GPU_MLP)
    def initialize(self,*args,GPU_MLP=False,verify_native_base=True):
        _initialize(self,*args,GPU_MLP=GPU_MLP);self.verify_native_base=verify_native_base
    monkeypatch.setattr(module.parent,'_initialize',raw)
    monkeypatch.setattr(module.parent,'_layer_init',initialize)
    monkeypatch.setattr(module,'select_pool',lambda torch,device,pools,index,GPU_MLP:(seen.append((index,GPU_MLP)),pool)[1])
    def cache(torch,device,stream,**kwargs):
        assert stream is common and kwargs==dict(GPU_MLP=True,pool=pool,document=3)
        return SimpleNamespace(stream=stream)
    monkeypatch.setattr(module.cache,'Cache',cache)
    layer=module.LocalLayer('torch','policy',1,'native',32212,'positions',pools={},document=3,GPU_MLP=True,verify_native_base=False)
    assert seen==[(1,True)] and layer.stream is common and not layer.verify_native_base
