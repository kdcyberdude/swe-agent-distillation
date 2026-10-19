from types import SimpleNamespace
from types import FunctionType

from benchmarks.training_perf import large_sft_shared_global_stage as module


def test_reset_uses_high_only_provider_and_recycle_keeps_shared_cache():
    assert module.Stage.reset.__globals__['reset_frames'] is module._reset_frames
    assert module._reset_frames.__globals__['fast'].global_layer.provider is module.attention.provider
    assert module.Stage.recycle is module.local.Stage.recycle


def test_actual_global_constructor_injects_shared_storage_and_correct_frame_before_allocation(monkeypatch):
    common=object();pool=SimpleNamespace(copy_stream=common);calls=[]
    def initialize(self,torch,policy,index,native,total,positions,*,GPU_MLP=False):
        assert _global_provider is module.attention.provider
        self.values=values.Cache(torch,'device','unused',GPU_MLP=GPU_MLP)
    monkeypatch.setattr(module.packing.GlobalLayer,'__init__',initialize)
    monkeypatch.setattr(module.local,'select_pool',lambda torch,device,pools,index,GPU_MLP:(calls.append(index),pool)[1])
    def cache(torch,device,stream,**kwargs):
        assert stream is common and kwargs==dict(pool=pool,document=2)
        return SimpleNamespace(stream=common)
    monkeypatch.setattr(module.local.cache,'Cache',cache)
    layer=module.GlobalLayer('torch','policy',59,'native',32212,'positions',pools={},document=2)
    assert calls==[59] and layer.stream is common


def test_finished_global_frame_releases_only_closed_pending_tensors(monkeypatch):
    import pytest
    memory=[0]
    class Tensor:
        dtype='float32'
        def __init__(self,count):self.count=count;memory[0]+=count*4
        def numel(self):return self.count
        def element_size(self):return 4
        def __del__(self):memory[0]-=self.count*4
    def joint(backend):
        def call():return backend
        return call
    operation=FunctionType((lambda:None).__code__,{'_joint':joint(SimpleNamespace(__name__='sft_single_BF16_high_PDS'))})
    frame=SimpleNamespace(backward_cursor=SimpleNamespace(finish=lambda:None),context=None,
        backward_operation=operation,pending=(Tensor(10),Tensor(20)))
    layer=object.__new__(module.GlobalLayer)
    layer.frame=frame;layer.values=SimpleNamespace(root_reads=0,leases={})
    layer.torch=SimpleNamespace(float32='float32',cuda=SimpleNamespace(memory_allocated=lambda:memory[0]))
    monkeypatch.setattr(module.packing.GlobalLayer,'finish',lambda self:{'original_checks':True})
    report=module.GlobalLayer.finish(layer)
    assert memory[0]==0 and frame.pending is None and report['finished_FP32_pending_bytes_released']==120
    frame.pending=(Tensor(10),Tensor(20));frame.context=object()
    with pytest.raises(AssertionError):module.GlobalLayer.finish(layer)
    assert memory[0]==120 and frame.pending is not None
