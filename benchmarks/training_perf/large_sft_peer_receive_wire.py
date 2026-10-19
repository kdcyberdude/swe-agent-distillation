"""One CPU receive worker per peer, with atomic H2D enqueue groups.

Retain original tags, buffers, per-peer request order, waits and host/GPU
leases. Independent peers can make progress while another receive waits.
The shared H2D stream's wait/copy/end-event group must not interleave.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import inspect
from threading import Lock
import textwrap

try:
    from . import large_sft_host_relay_wire as parent
except ImportError:
    import large_sft_host_relay_wire as parent

POLICY='one_serial_receive_worker_per_peer_atomic_shared_H2D_enqueue'
SEAMS=[
    ('with self.torch.cuda.stream(self.recv_stream):','with self.recv_enqueue_lock,self.torch.cuda.stream(self.recv_stream):'),
    ('self.recv_pool.submit(receive)','self.recv_pools[src].submit(receive)'),
]


def receive_source():
    original=textwrap.dedent(inspect.getsource(parent.Runtime.irecv));changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.Runtime.irecv.__globals__}
exec(compile(receive_source(),__file__+':same_receive_with_peer_progress_and_atomic_enqueue','exec'),scope)


class Runtime(parent.Runtime):
    irecv=scope['irecv']

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.receive_peers=sorted({r['peer'] for r in self.recv_rows})
        self.recv_pools={};self.recv_enqueue_lock=Lock()

    def execute(self,compute):
        assert self.send_pool is self.recv_pool is None and not self.recv_pools
        initialize=lambda:self.torch.cuda.set_device(self.rank)
        with ExitStack() as contexts:
            self.send_pool=contexts.enter_context(ThreadPoolExecutor(max_workers=1,initializer=initialize))
            self.recv_pools={peer:contexts.enter_context(ThreadPoolExecutor(max_workers=1,initializer=initialize))
                for peer in self.receive_peers}
            try:result=parent.parent.Runtime.execute(self,compute)
            finally:self.send_pool=None;self.recv_pools={}
        assert all(f is None or f.done() for f in self.output_requests)
        return {**result,'host_relay':dict(policy=parent.POLICY,progress_workers_closed=True,
            pinned_host_bytes=sum(v.numel()*v.element_size() for v in self.host_inputs+self.host_outputs),
            only_CPU_byte_tensors_submitted_to_Gloo=True,original_default_NCCL_world_preserved=True),
            'peer_receive_progress':dict(policy=POLICY,peers=self.receive_peers,all_workers_closed=True,
                atomic_shared_H2D_enqueue=True)}
