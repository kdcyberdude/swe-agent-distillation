from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_async_cache as pipeline
from benchmarks.training_perf import large_sft_async_cache_run as worker


class Event:
    def record(self,stream):self.stream = stream
    def query(self):return True


class Stream:
    def __init__(self,*args,**kwargs):self.waits = []
    def wait_event(self,event):self.waits.append(event)
    def synchronize(self):self.joined = True


class Cuda:
    Event,Stream = Event,Stream
    def __init__(self):self.current = Stream()
    def current_stream(self):return self.current
    @contextmanager
    def stream(self,current):
        old,self.current = self.current,current
        try:yield
        finally:self.current = old


class Value:
    dtype,device,shape,_version = 'bf16','cuda',(1,4,5376),0
    def __init__(self,index=0):self.index,self.consumers = index,[]
    def stride(self):return (4*5376,5376,1)
    def storage_offset(self):return 0
    def data_ptr(self):return self.index+1
    def record_stream(self,stream):self.consumers.append(stream)
    def numel(self):return 16
    def element_size(self):return 2


def test_root_prefetch_order_is_joined_and_original_layer_methods_restore(monkeypatch):
    cuda = Cuda()
    torch = SimpleNamespace(cuda=cuda)
    weights = SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(device='cuda')),
        cursor=SimpleNamespace(stage='forward'),failed=False)
    manager = pipeline.Manager(torch,weights,0)
    packed = []
    def load(*args):
        value = Value(len(packed))
        packed.append(value)
        return value
    monkeypatch.setattr(pipeline.arena,'load',load)
    layers = [SimpleNamespace(forward=lambda value:value) for _ in range(60)]
    originals = [layer.forward for layer in layers]
    values = [Value(i) for i in range(60)]
    rows = [dict(layer=i,objective=0) for i in range(60)]
    with pipeline.root_layers(SimpleNamespace(text_model=SimpleNamespace(layers=layers)),weights,manager):
        for i in range(60):
            manager.register(rows[i],lambda value:('cuda',(),{}))
            assert layers[i].forward(values[i]) is values[i]
            manager.complete(rows[i],values[i])
        weights.cursor.stage = 'recompute'
        for i in reversed(range(60)):
            assert manager.consume(rows[i]) is packed[59-i]
            layers[i].forward(values[i])
    manager.finish()
    assert manager.closed and len(cuda.current.waits) == 60
    assert all(p.consumers == [cuda.current] for p in packed)
    assert all(layer.forward is old for layer,old in zip(layers,originals))


def test_early_root_copy_rejects_changed_version():
    manager = pipeline.Manager(SimpleNamespace(cuda=Cuda()),
        SimpleNamespace(backend=SimpleNamespace(owner=SimpleNamespace(device='cuda'))),0)
    row,value = dict(objective=0,layer=0),Value()
    manager.register(row,lambda value:('cuda',(),{}))
    manager.start(0,value)
    value._version = 1
    with pytest.raises(AssertionError,match='Root changed'):manager.complete(row,value)


def test_prefetched_GPU_O_remains_registered_until_original_projection_takes_it():
    cuda = Cuda()
    state = object.__new__(pipeline.Cache)
    value = Value()
    state.entries,state.pending_O,state.gpu_bytes = {45:('gpu',value)},{},32
    state.torch = SimpleNamespace(cuda=cuda)
    state.prepare(45)
    assert 45 in state.entries and state.gpu_bytes == 32
    assert state.take(45) is value
    assert not state.entries and not state.pending_O and state.gpu_bytes == 0
    assert value.consumers == [cuda.current]


def test_async_provider_and_binding_share_ACTIVE_and_root_namespace():
    assert worker.cache.binding.__wrapped__.__globals__ is worker.cache.wrap_provider.__globals__
    assert worker.cache.boundary.__wrapped__.__globals__['_managers'] is pipeline.MANAGERS
    assert worker.cache.boundary.__wrapped__.__globals__['ROWS'] is worker.parent.parent.parent.ROWS


def test_async_slab_copy_waits_for_producer_and_records_source_lifetime(monkeypatch):
    cuda = Cuda()
    manager = SimpleNamespace(stream=Stream(),events=[],D2H_calls=0)
    class Bytes:
        dtype,is_cuda = 'u8',True
        def __init__(self,data):self.data,self.consumers = memoryview(data),[]
        def numel(self):return len(self.data)
        def is_contiguous(self):return True
        def __getitem__(self,key):return Bytes(self.data[key])
        def copy_(self,value,*,non_blocking):
            assert non_blocking and cuda.current is manager.stream
            self.data[:] = value.data
        def record_stream(self,stream):self.consumers.append(stream)
    torch = SimpleNamespace(cuda=cuda,uint8='u8',empty=lambda size,**kwargs:Bytes(bytearray(size)))
    monkeypatch.setattr(pipeline.arena,'SLAB_BYTES',32)
    monkeypatch.setitem(pipeline._copy.__globals__,'SLAB_BYTES',32)
    pool = pipeline.AsyncArena(torch,manager)
    value = Bytes(bytearray(range(50)))
    parts = pool.store(value)
    assert b''.join(bytes(p.data) for p in parts) == bytes(range(50))
    assert value.consumers == [manager.stream]
    assert manager.stream.waits == manager.events
    assert manager.events[0].stream is cuda.current
    assert manager.D2H_calls == 1
