"""Observe conservative CUDA completion bounds without per-operation waits.

The caller records a CPU lower bound before the unchanged operation, then
submits its metadata here. One owning-device thread queries the queued end
events in order. Its CPU timestamp after a successful query is an upper bound.
Runtime GPU/source/counter verification and sustained-run integration remain
separate requirements; CPU tests do not establish those qualifications.
"""
import math
from queue import Full,Queue
from threading import Thread,get_ident
import time


class Observer:
    def __init__(self,torch,rank):
        assert type(rank) is int and rank in range(6) and torch.cuda.current_device()==rank
        self.torch,self.rank=torch,rank;self.device=torch.device('cuda',rank)
        self.stream=torch.cuda.current_stream(self.device);self.owner=get_ident()
        self.pending=Queue(maxsize=8192);self.rows=[];self.error=None;self.closed=False
        self.started=time.monotonic()
        self.thread=Thread(target=self.observe,name=f'large_sft_completion_GPU{rank}',daemon=True)
        self.thread.start()

    def check_error(self):
        if self.error is not None:raise RuntimeError('CUDA completion observer failed') from self.error

    def submit(self,sample,enqueue_before):
        self.check_error()
        assert not self.closed and get_ident()==self.owner
        assert self.torch.cuda.current_stream(self.device)==self.stream
        assert type(sample['repetition']) is int and sample['repetition']>0
        assert sample['rank']==self.rank and sample['phase'] in ('forward','backward','head')
        assert all(type(sample[key]) is int for key in ('rank','layer','document','start','end'))
        assert 0<=sample['layer']<=60 and sample['document'] in range(6) and 0<=sample['start']<sample['end']
        assert math.isfinite(enqueue_before) and 0<=enqueue_before<time.monotonic()
        event=self.torch.cuda.Event();event.record(self.stream)
        row={**sample,'enqueue_before_monotonic_seconds':enqueue_before}
        while True:
            self.check_error()
            try:self.pending.put((row,event),timeout=.1);break
            except Full:continue

    def observe(self):
        try:
            self.torch.cuda.set_device(self.rank)
            while True:
                item=self.pending.get()
                if item is None:return
                row,event=item
                while not event.query():time.sleep(.001)
                completed=time.monotonic()
                assert completed>row['enqueue_before_monotonic_seconds']
                self.rows.append({**row,'completion_observed_monotonic_seconds':completed})
        except BaseException as error:self.error=error

    def finish(self):
        """Call after the worker's existing final CUDA synchronization."""
        assert not self.closed and get_ident()==self.owner
        self.check_error();self.closed=True
        while True:
            self.check_error()
            try:self.pending.put(None,timeout=.1);break
            except Full:continue
        self.thread.join(timeout=10)
        self.check_error();assert not self.thread.is_alive(),'Completion observer did not retire after final CUDA synchronization'
        assert self.pending.empty()
        return dict(rank=self.rank,coverage_monotonic_seconds=[self.started,time.monotonic()],samples=self.rows,
            observed_operations=len(self.rows),all_events_observed_and_observer_thread_closed=True,
            CPU_lower_before_enqueue_and_upper_after_CUDA_query=True,actual_GPU_execution_verified=False,
            sustained_MFU_qualified=False,counters_energy_quality_verified=False)
