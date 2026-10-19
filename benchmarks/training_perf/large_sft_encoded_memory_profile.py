"""Bound non-record allocator use while retaining whole-worker peak guards.

Only encoded bytes still owned by caches are subtracted. Retired tensors and
pending copies therefore enlarge the bound instead of disappearing from it.
No GPU synchronization or allocation is added by this observer.
"""
from contextlib import contextmanager

ACTIVE=None


class Meter:
    def __init__(self,torch):
        self.torch=torch;self.execution=None;self.samples=[];self.originals=[]
        self.allocated_peak=self.reserved_peak=self.non_record_bound=0
        self.last_resident=0;self.restored=False

    def resident(self):
        if self.execution is None:return 0
        return sum(layer.values.bytes for state in self.execution.states for layer in state.layers)

    def peaks(self):
        allocated=self.old_allocated();reserved=self.old_reserved()
        self.allocated_peak=max(self.allocated_peak,allocated)
        self.reserved_peak=max(self.reserved_peak,reserved)
        return allocated,reserved

    def interval(self,resident):
        allocated,_=self.peaks()
        assert allocated>=resident>=0
        self.non_record_bound=max(self.non_record_bound,allocated-min(self.last_resident,resident))

    def observe(self,layer,phase,original,*args):
        before=self.resident();self.interval(before)
        self.torch.cuda.reset_peak_memory_stats()
        result=original(*args)
        after=self.resident();allocated,reserved=self.peaks()
        assert allocated>=max(before,after)
        bound=allocated-min(before,after);self.non_record_bound=max(self.non_record_bound,bound)
        self.last_resident=after
        self.samples.append(dict(repetition=self.execution.repetition,document=layer.values.document,
            layer=layer.index,phase=phase,start=args[1] if phase=='forward' else args[0],
            encoded_owned_before=before,encoded_owned_after=after,
            interval_peak_allocated_bytes=allocated,interval_peak_reserved_bytes=reserved,
            non_record_allocated_upper_bound_bytes=bound))
        return result

    def attach(self,execution):
        assert self.execution is None;self.execution=execution
        for state in execution.states:
            for layer in state.layers:
                for phase in ('forward','backward'):
                    original=getattr(layer,phase)
                    def measured(*args,_layer=layer,_phase=phase,_original=original):
                        return self.observe(_layer,_phase,_original,*args)
                    self.originals.append((layer,phase,original,measured));setattr(layer,phase,measured)

    @contextmanager
    def binding(self):
        global ACTIVE
        assert ACTIVE is None;ACTIVE=self
        cuda=self.torch.cuda;self.old_allocated=cuda.max_memory_allocated;self.old_reserved=cuda.max_memory_reserved
        def allocated(device=None):
            self.allocated_peak=max(self.allocated_peak,self.old_allocated(device));return self.allocated_peak
        def reserved(device=None):
            self.reserved_peak=max(self.reserved_peak,self.old_reserved(device));return self.reserved_peak
        cuda.max_memory_allocated=allocated;cuda.max_memory_reserved=reserved
        try:yield self
        finally:
            self.interval(self.resident())
            assert cuda.max_memory_allocated is allocated and cuda.max_memory_reserved is reserved and ACTIVE is self
            for layer,phase,original,measured in self.originals:
                assert getattr(layer,phase) is measured;setattr(layer,phase,original)
            cuda.max_memory_allocated=self.old_allocated;cuda.max_memory_reserved=self.old_reserved
            ACTIVE=None;self.originals.clear();self.restored=True

    def report(self):
        assert self.restored and self.resident()==0
        return dict(samples=self.samples,whole_worker_peak_allocated_bytes=self.allocated_peak,
            whole_worker_peak_reserved_bytes=self.reserved_peak,
            non_record_allocated_upper_bound_bytes=self.non_record_bound,
            all_wrappers_and_whole_worker_peak_API_restored=True,
            scope=__doc__)
