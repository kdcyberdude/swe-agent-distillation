"""One-layer host-field lookahead without advancing any cache cursor.

Prepare the current layer first, then enqueue missing host reads needed by the
next lower layer/root anchor. Original joins, arithmetic, encoded reads, slot
retirement and all host ownership/version checks stay in their original calls.
GPU2 is excluded until its separate memory-recovery path is integrated.
"""
from contextlib import contextmanager

try:
    from . import large_sft_root_anchor_cache as roots
except ImportError:
    import large_sft_root_anchor_cache as roots


def enqueue(plan,current,start):
    target=current.root_index-1
    if target<plan.indices[0]:return dict(fields=0,bytes=0,reads=0)
    anchor=plan.indices[0]+((target-plan.indices[0])//3)*3
    requests=[]
    for index in range(anchor,target+1):
        state=plan.caches[index]
        assert state.root_plan is plan and state.root_index==index
        assert state.document==current.document and state.total==current.total,'Lookahead crossed document ownership'
        needed=('root','O','down') if index==anchor else ('O','down')
        # Compressed MLP down values are GPU fields. Leave their original
        # encoded read on the consumer; only actual host fields can prefetch.
        names=[name for name,_ in state.host_fields if index==target or name in needed]
        missing=[name for name in names if (index,start,name) not in plan.data]
        if missing:requests.append((state,missing))
    fields=bytes_=0
    for state,names in requests:
        # Original read_host validates the exact document/generation/slot
        # version and queues on its owning copy stream. Never join here.
        plan.read_host(state,start,names)
        fields+=len(names);bytes_+=min(1024,state.total-start)*sum(dict(state.host_fields)[name] for name in names)*2
    return dict(fields=fields,bytes=bytes_,reads=len(requests))


@contextmanager
def binding(*,rank):
    assert rank in range(6)
    proof=dict(rank=rank,enabled=rank!=2,restored=False,failed=True,contexts=[])
    if rank==2:
        try:yield proof;proof['failed']=False
        finally:proof['restored']=True
        return
    original=roots.Roots.prepare;stats={}
    def prepare(self,state,start):
        fields=original(self,state,start)
        row=stats.setdefault(self,dict(calls=0,prefetched_fields=0,prefetched_logical_bytes=0,read_host_calls=0))
        queued=enqueue(self,state,start);row['calls']+=1
        row['prefetched_fields']+=queued['fields'];row['prefetched_logical_bytes']+=queued['bytes'];row['read_host_calls']+=queued['reads']
        return fields
    roots.Roots.prepare=prepare
    try:
        yield proof
        assert all(not plan.data and not plan.roots for plan in stats),'Lookahead left unread host fields'
        proof['failed']=False
    finally:
        assert roots.Roots.prepare is prepare
        roots.Roots.prepare=original;proof['restored']=True
        proof['contexts']=[dict(indices=list(plan.indices),**row) for plan,row in stats.items()]
