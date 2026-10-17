"""Shared BF16 token-slot ownership and mutation guards for overlap proofs.

Slots have disjoint storage and independent Tensor version counters. Reuse is
legal only after every old host read has been enqueued on the same copy stream
as the next write. This ledger checks declarations; a CUDA copy proof and real
decoder lifetimes are still required before integrating it into training.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Lease:
    slot:int
    generation:int
    document:int
    start:int
    tokens:int


def independent_views(torch,storage,elements,count):
    assert elements>0 and count>=2 and storage.nbytes()==elements*count*2
    # set_ on separate empty Tensors avoids a slab-wide version counter.
    return tuple(torch.empty(0,dtype=torch.bfloat16).set_(storage,index*elements,
        (elements,),(1,)) for index in range(count))


class Slots:
    def __init__(self,values,copy_stream):
        assert len(values)>=2 and all(value.ndim==1 and value.numel()==values[0].numel() for value in values)
        self.values,self.copy_stream=tuple(values),copy_stream
        self.free=list(range(len(values)));self.generations=[0]*len(values)
        self.active={};self.keys=set();self.acquires=self.retirements=self.peak=0

    def acquire(self,document,start,tokens):
        assert type(document) is int and document>=0 and start>=0 and start%1024==0 and 0<tokens<=1024
        key=document,start
        assert key not in self.keys,'Duplicate live document block'
        if not self.free:raise RuntimeError('Shared token-slot capacity exhausted')
        slot=self.free.pop(0);self.generations[slot]+=1
        lease=Lease(slot,self.generations[slot],document,start,tokens)
        self.active[slot]=dict(lease=lease,version=None,reads=0)
        self.keys.add(key);self.acquires+=1;self.peak=max(self.peak,len(self.active))
        return lease

    def owned(self,lease):
        row=self.active.get(lease.slot)
        assert row is not None and row['lease']==lease,'Stale document/slot generation'
        return row

    def written(self,lease,stream):
        assert stream is self.copy_stream,'All slot writes and reads require one copy stream'
        row=self.owned(lease);assert row['version'] is None,'Slot already committed'
        row['version']=self.values[lease.slot]._version

    def read(self,lease):
        row=self.owned(lease);assert row['version'] is not None,'Uncommitted slot'
        value=self.values[lease.slot]
        assert value._version==row['version'],'Committed slot mutated'
        return value

    def read_enqueued(self,lease,stream):
        assert stream is self.copy_stream,'All slot writes and reads require one copy stream'
        self.read(lease);self.active[lease.slot]['reads']+=1

    def retire(self,lease):
        self.read(lease);row=self.owned(lease)
        assert row['reads']>0,'Retire only after the final old host read is enqueued'
        del self.active[lease.slot];self.keys.remove((lease.document,lease.start))
        self.free.append(lease.slot);self.retirements+=1

    def finish(self):
        assert not self.active and not self.keys and len(self.free)==len(self.values)
        assert self.acquires==self.retirements
        return dict(acquires=self.acquires,retirements=self.retirements,peak_live_slots=self.peak,
            generations=list(self.generations),all_slots_released=True)
