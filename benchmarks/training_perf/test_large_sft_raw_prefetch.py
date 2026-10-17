from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_group1_run as group1
from benchmarks.training_perf import large_sft_raw_prefetch as prefetch


def setup(monkeypatch):
    monkeypatch.setattr(prefetch,'REPORTS',[])
    events = []
    class Stream:
        def __init__(self,device=None):pass
        def wait_event(self,event):assert event.recorded
        def synchronize(self):
            for event in events:event.complete = True
    main = Stream()
    current = [main]
    class Event:
        def __init__(self):
            self.recorded = self.complete = False
            events.append(self)
        def record(self,stream):self.recorded = True
        def query(self):return self.complete
    @contextmanager
    def stream(value):
        old,current[0] = current[0],value
        try:yield
        finally:current[0] = old
    monkeypatch.setattr(torch.cuda,'Stream',Stream)
    monkeypatch.setattr(torch.cuda,'Event',Event)
    monkeypatch.setattr(torch.cuda,'stream',stream)
    monkeypatch.setattr(torch.cuda,'current_stream',lambda *args:current[0])
    monkeypatch.setattr(torch.cuda,'synchronize',lambda *args:main.synchronize())
    monkeypatch.setattr(torch.Tensor,'record_stream',lambda *args:None)
    transport = group1.base.load(group1.base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py','raw_prefetch_transport_CPU')
    original = group1.base.load(group1.base.RESEARCH/
        'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py','raw_prefetch_cursor_CPU')
    cursor = group1.cursor(original)
    backend = object.__new__(transport.GPUTransport)
    backend.owner = SimpleNamespace(device=torch.device('cpu'),native=SimpleNamespace(
        clear_native_marlin_gpu_cache=lambda:None))
    backend.torch,backend.rank,backend.group = torch,2,None
    backend.failed,backend.selected,backend.rows,backend.collectives = False,None,{},[]
    backend.local = SimpleNamespace()
    backend.buffers = [dict(value=torch.empty(36,dtype=torch.uint8),state='RETIRED') for _ in range(4)]
    for slot in backend.buffers:slot['stamp'] = transport.identity(slot['value'])
    expected = {layer:torch.arange(36,dtype=torch.uint8)+layer for layer in range(60)}
    backend.canonical = {}
    backend.layout = {}
    layers = {}
    for layer,value in expected.items():
        shard = value[12:18].clone()
        backend.canonical[layer] = shard,transport.identity(shard)
        layers[shard.data_ptr()] = layer
        backend.layout[layer] = dict(bytes=36,shard_bytes=6,entries=[dict(
            key=('checkpoint',f'layer{layer}'),shape=(2,32),qoffset=0,qbytes=32,soffset=32,sbytes=4)])
    launched = []
    def gather(output,value,*,group,async_op):
        assert async_op is False
        layer = layers[value.data_ptr()]
        output.copy_(expected[layer])
        launched.append(layer)
    backend.dist = SimpleNamespace(all_gather_into_tensor=gather)
    backend.drain = lambda:None
    backend.check_peak = lambda:None
    weights = cursor.GroupWeights(backend,lambda event,error:None,enabled=True)
    return weights,backend,expected,launched


def test_all120_original_windows_preserve_every_raw_byte_and_retirement(monkeypatch):
    weights,backend,expected,launched = setup(monkeypatch)
    old_enter = weights.enter_layer
    old_methods = {name:getattr(backend,name) for name in ('check_input','gather','make_ready')}
    with prefetch.scope(torch,weights):
        for phase,layer in weights.cursor.windows:
            weights.begin(phase,layer)
            assert torch.equal(weights.rows[layer]['output'],expected[layer])
            if phase == 'forward':weights.enter_layer(layer)
            else:
                with weights.recompute():weights.enter_layer(layer)
                weights.enter_layer(layer)
                with weights.vjp(layer):pass
                weights.backward_complete()
            weights.retire()
    assert launched == list(range(60))+list(range(59,-1,-1))
    assert len(backend.collectives) == 120 and not backend.rows
    assert all(slot['state'] == 'RETIRED' for slot in backend.buffers)
    assert weights.enter_layer == old_enter
    assert all(getattr(backend,k) == v for k,v in old_methods.items())
    assert prefetch.REPORTS == [dict(objective=0,launched=118,adopted=118,cold_gathers=2,
        skipped_same_slot_boundaries=1,closed=True,failed=False)]


def test_mutated_canonical_input_rejected_before_adoption(monkeypatch):
    weights,backend,_,_ = setup(monkeypatch)
    with pytest.raises(AssertionError):
        with prefetch.scope(torch,weights):
            weights.begin('forward',0)
            weights.enter_layer(0)
            weights.retire()
            backend.canonical[1][0].add_(1)
            weights.begin('forward',1)
    assert weights.failed and backend.failed
    assert prefetch.REPORTS[0]['failed'] and not prefetch.REPORTS[0]['closed']
    assert backend.buffers[1]['state'] == 'INFLIGHT'
