from threading import Event,get_ident
from types import SimpleNamespace
import time

import pytest

from benchmarks.training_perf import large_sft_completion_bounds as m


class CUDA:
    def __init__(self,rank,ready=True,error=False):
        self.rank=rank;self.ready=ready;self.error=error;self.stream=object();self.events=[];self.devices=[];self.query_threads=[]
    def current_device(self):return self.rank
    def current_stream(self,device):return self.stream
    def set_device(self,rank):self.devices.append((rank,get_ident()))
    def Event(self):
        ready=Event()
        if self.ready:ready.set()
        def query():
            self.query_threads.append(get_ident())
            if self.error:raise ValueError('deliberate query failure')
            return ready.is_set()
        event=SimpleNamespace(ready=ready,query=query,record=lambda stream:stream is self.stream)
        self.events.append(event);return event


def torch(cuda):return SimpleNamespace(cuda=cuda,device=lambda name,index:(name,index))


def sample(start=0):return dict(repetition=1,rank=5,layer=59,document=2,phase='backward',start=start,end=start+1024)


def test_background_queries_owning_device_and_returns_strict_common_clock_bounds_without_synchronizing():
    cuda=CUDA(5);observer=m.Observer(torch(cuda),5);before=time.monotonic();observer.submit(sample(),before)
    result=observer.finish();row=result['samples'][0]
    assert row['enqueue_before_monotonic_seconds']==before<row['completion_observed_monotonic_seconds']
    assert result['coverage_monotonic_seconds'][0]<=before<row['completion_observed_monotonic_seconds']<=result['coverage_monotonic_seconds'][1]
    assert cuda.devices==[(5,observer.thread.ident)] and set(cuda.query_threads)=={observer.thread.ident}
    assert result['observed_operations']==1 and result['all_events_observed_and_observer_thread_closed']
    assert not result['actual_GPU_execution_verified'] and not result['sustained_MFU_qualified']
    with pytest.raises(AssertionError):observer.submit(sample(),time.monotonic())


def test_pending_event_does_not_block_submit_or_allow_later_event_to_be_credited_first():
    cuda=CUDA(5,ready=False);observer=m.Observer(torch(cuda),5)
    observer.submit(sample(),time.monotonic());observer.submit(sample(1024),time.monotonic())
    cuda.events[1].ready.set();assert observer.rows==[]
    released=time.monotonic();cuda.events[0].ready.set();result=observer.finish()
    assert [row['start'] for row in result['samples']]==[0,1024]
    assert all(row['completion_observed_monotonic_seconds']>=released for row in result['samples'])


def test_failed_query_is_propagated_before_accepting_more_work():
    cuda=CUDA(5,error=True);observer=m.Observer(torch(cuda),5);observer.submit(sample(),time.monotonic())
    observer.thread.join(timeout=1);assert not observer.thread.is_alive()
    with pytest.raises(RuntimeError,match='observer failed') as caught:observer.finish()
    assert isinstance(caught.value.__cause__,ValueError)
    with pytest.raises(RuntimeError,match='observer failed'):observer.submit(sample(1024),time.monotonic())


def test_warm_excluded_foreign_rank_stream_and_nonfinite_bounds_rejected_before_event_record():
    cuda=CUDA(5);observer=m.Observer(torch(cuda),5)
    for changed,bound in (({**sample(),'repetition':0},time.monotonic()),({**sample(),'rank':6},time.monotonic()),
                          (sample(),float('nan')),(sample(),-1)):
        with pytest.raises(AssertionError):observer.submit(changed,bound)
    stream=cuda.stream;cuda.stream=object()
    with pytest.raises(AssertionError):observer.submit(sample(),time.monotonic())
    cuda.stream=stream
    assert not cuda.events and observer.finish()['observed_operations']==0
    with pytest.raises(AssertionError):m.Observer(torch(cuda),6)
