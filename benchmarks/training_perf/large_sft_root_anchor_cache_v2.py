"""Share the compute allocator pool while preserving copy-stream ordering.

The first root cache hit the original allocator cap with2GiB reserved slack.
Allocate H2D destinations on the compute stream; each owning copy stream waits
for prior compute uses before writing, and the consumer waits for the copy.
No allocator cap, bytes, field lifetime or arithmetic changes.
"""
from contextlib import contextmanager

try:
    from . import large_sft_root_anchor_cache as parent
except ImportError:
    import large_sft_root_anchor_cache as parent


def read_host(self,state,start,names):
    self.stream_check();tokens=self.size(start,state);source=state.check(start)
    current=self.torch.cuda.current_stream(self.device)
    for group in parent.ranges(state.host_fields,names,tokens):
        payload=self.torch.empty(group['end']-group['start'],device=self.device,dtype=self.torch.bfloat16)
        reusable=self.torch.cuda.Event();reusable.record(current)
        with self.torch.cuda.stream(state.stream):
            # Allocator reuse on the compute stream does not itself order a
            # write on a different stream after the allocation's previous use.
            state.stream.wait_event(reusable)
            payload.copy_(source[group['start']:group['end']],non_blocking=True)
            state.pool.read_enqueued(state.leases[start],state.stream)
            ready=self.torch.cuda.Event();ready.record(state.stream)
        payload.record_stream(state.stream)
        for name,offset,size in group['fields']:
            key=state.root_index,start,name;assert key not in self.data
            value=payload[offset-group['start']:offset-group['start']+size].view(1,tokens,size//tokens)
            self.data[key]=self.row(value,ready)
            self.copied[name]=self.copied.get(name,0)+size*2
        self.observe()


@contextmanager
def binding(*,debug=True):
    original=parent.Roots.read_host;initialize=parent.Roots.__init__;plans=[]
    def create(self,*args,**kwargs):initialize(self,*args,**kwargs);plans.append(self)
    parent.Roots.read_host=read_host;parent.Roots.__init__=create
    try:
        with parent.binding(debug=debug) as proof:
            proof['H2D_allocation_stream']='compute'
            proof['copy_waits_for_previous_compute_uses']=True
            try:yield proof
            finally:
                proof['contexts_diagnostic']=[dict(indices=p.indices,root_hash_checks=p.checked_count,
                    stored_forward_root_hashes=p.stored_hashes,reconstructed_epilogues=p.reconstructed,
                    logical_borrow_peak_bytes=p.logical_peak,live_fields=len(p.data),live_roots=len(p.roots),
                    unchecked_forward_roots=len(p.expected)-len(p.checked),
                    actual_host_H2D_bytes_by_field=dict(p.copied)) for p in plans]
    finally:
        parent.Roots.read_host=original;parent.Roots.__init__=initialize
