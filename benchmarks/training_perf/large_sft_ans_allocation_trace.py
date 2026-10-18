"""Bounded callback-owner lifetime trace; allocation behavior stays unchanged."""
from contextlib import contextmanager

try:
    from . import large_sft_ans_torch_allocator as allocation
except ImportError:
    import large_sft_ans_torch_allocator as allocation

Original=allocation.Buffer
MAX_EVENTS=1024


class Trace:
    def __init__(self):
        self.events=[]
        self.live={}
        self.next_ticket=0
        self.peak=0

    def reserve(self):
        # Keep room for every outstanding owner's eventual release.
        assert len(self.events)+len(self.live)+2<=MAX_EVENTS,'Callback trace event budget exhausted'

    def acquire(self,count,stream):
        ticket=self.next_ticket;self.next_ticket+=1
        row=dict(ticket=ticket,bytes=count,device=int(stream.device),stream=int(stream.ptr))
        self.live[ticket]=row
        self.events.append(dict(event='allocate',**row))
        self.peak=max(self.peak,sum(r['bytes'] for r in self.live.values()))
        return ticket

    def release(self,ticket):
        row=self.live.pop(ticket)
        self.events.append(dict(event='release',**row))
        assert len(self.events)<=MAX_EVENTS

    def report(self):
        return dict(events=self.events,allocation_calls=self.next_ticket,peak_live_requested_bytes=self.peak,
            live_requested_bytes=sum(r['bytes'] for r in self.live.values()),all_callback_owners_closed=not self.live,
            maximum_events=MAX_EVENTS,
            scope='Native callback owner creation/release order only; no tensor values or allocator behavior changes. Not a Torch block-lifetime or allocation-failure-at-peak trace, GPU timing or stage-fit proof.')


@contextmanager
def binding():
    assert allocation.Buffer is Original,'Another callback buffer binding is active'
    trace=Trace();proof=dict(source_restored=False)

    class TracedBuffer(Original):
        def __init__(self,value,stream,ledger):
            trace.reserve()
            super().__init__(value,stream,ledger)
            self.trace_ticket=trace.acquire(self.count,stream)

        def __del__(self):
            if hasattr(self,'trace_ticket'):
                trace.release(self.trace_ticket)
                super().__del__()

    allocation.Buffer=TracedBuffer
    try:
        yield trace,proof
    finally:
        assert allocation.Buffer is TracedBuffer
        allocation.Buffer=Original
        proof['source_restored']=True
