"""Join every P2P request to the current stream before its next operation.

ProcessGroupNCCL already waits for the caller's stream before each request.
The additional waits serialize communication against subsequent current-stream
compute. They do not block the CPU or change packets, slots or compute order.
The compiled program must also pass the original blocking-rendezvous drain.
"""
import inspect
import textwrap

try:
    from . import large_sft_overlap_wire_runtime as parent
except ImportError:
    import large_sft_overlap_wire_runtime as parent

POLICY='join_every_send_and_receive_to_current_stream'
SEAMS=[
    ('    torch,dist=self.torch,self.dist\n',
     '    torch,dist=self.torch,self.dist;immediate_joins=0\n'),
    ("            work=dist.irecv(value,src=row['peer'])\n",
     "            work=dist.irecv(value,src=row['peer'])\n"
     '            work.wait();immediate_joins+=1\n'),
    ("            self.pending_sends[slot]=dist.isend(value,dst=row['peer']);self.sends+=1\n",
     "            self.pending_sends[slot]=dist.isend(value,dst=row['peer']);self.sends+=1\n"
     '            self.pending_sends[slot].wait();immediate_joins+=1\n'),
    ('    return dict(passes=self.passes,sends=self.sends,receives=self.receives,computes=self.computes,\n',
     '    return dict(communication_join_policy=POLICY,immediate_request_stream_joins=immediate_joins,\n'
     '        passes=self.passes,sends=self.sends,receives=self.receives,computes=self.computes,\n'),
]


def source():
    original=textwrap.dedent(inspect.getsource(parent.Runtime.execute));changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**vars(parent),'POLICY':POLICY}
exec(compile(source(),__file__+':same_packets_with_immediate_stream_joins','exec'),scope)


class Runtime(parent.Runtime):
    execute=scope['execute']
