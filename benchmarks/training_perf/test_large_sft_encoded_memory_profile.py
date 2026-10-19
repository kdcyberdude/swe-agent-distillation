from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_encoded_memory_profile as memory
from benchmarks.training_perf import large_sft_overlap_VJP_memory_pipeline as worker


class CUDA:
    def __init__(self):self.allocated=6;self.peak=10;self.reserved=12;self.reserved_peak=16
    def max_memory_allocated(self,device=None):return self.peak
    def max_memory_reserved(self,device=None):return self.reserved_peak
    def reset_peak_memory_stats(self):self.peak=self.allocated;self.reserved_peak=self.reserved


def test_cache_bytes_bound_and_global_peaks_survive_local_resets():
    cuda=CUDA();torch=SimpleNamespace(cuda=cuda);values=SimpleNamespace(bytes=0,document=0)
    def forward(hidden,start):
        cuda.peak=18;cuda.reserved_peak=24;cuda.allocated=12;values.bytes=4;return hidden
    def backward(start,incoming,parameters):
        cuda.peak=26;cuda.reserved_peak=32;cuda.allocated=6;values.bytes=0;return incoming
    layer=SimpleNamespace(index=24,values=values,forward=forward,backward=backward)
    execution=SimpleNamespace(states=[SimpleNamespace(layers=[layer])],repetition=1)
    raw_allocated=cuda.max_memory_allocated;raw_reserved=cuda.max_memory_reserved
    with memory.Meter(torch).binding() as meter:
        meter.attach(execution);value=object()
        assert layer.forward(value,0) is value
        assert layer.backward(0,value,[]) is value
        cuda.reset_peak_memory_stats()
        assert cuda.max_memory_allocated()==26 and cuda.max_memory_reserved()==32
    proof=meter.report()
    assert proof['whole_worker_peak_allocated_bytes']==26
    assert proof['whole_worker_peak_reserved_bytes']==32
    assert proof['non_record_allocated_upper_bound_bytes']==26
    assert [(s['encoded_owned_before'],s['encoded_owned_after']) for s in proof['samples']]==[(0,4),(4,0)]
    assert layer.forward is forward and layer.backward is backward
    assert cuda.max_memory_allocated==raw_allocated and cuda.max_memory_reserved==raw_reserved
    assert memory.ACTIVE is None


def test_failure_restores_observers_and_source_only_inserts_admitted_binding():
    cuda=CUDA();torch=SimpleNamespace(cuda=cuda)
    def fail(*args):raise RuntimeError('retained failure')
    layer=SimpleNamespace(index=4,values=SimpleNamespace(bytes=0,document=0),forward=fail,backward=fail)
    execution=SimpleNamespace(states=[SimpleNamespace(layers=[layer])],repetition=0)
    with pytest.raises(RuntimeError,match='retained failure'):
        with memory.Meter(torch).binding() as meter:
            meter.attach(execution);layer.forward(None,0)
    assert meter.restored and memory.ACTIVE is None and layer.forward is fail and layer.backward is fail
    assert worker.source().replace(worker.AFTER,worker.BEFORE,1)==worker.parent.source()
    assert worker.main.__globals__['cleanup_ranks'] is worker.cleanup_ranks
    assert worker.cleanup_ranks.__globals__['__file__']==worker.__file__
