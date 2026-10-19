from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_overlap_wire_runtime as m


def fixture():
    events=[];pending=[];device=torch.device('cpu')
    api=SimpleNamespace(device=lambda *args:device,bfloat16=torch.bfloat16,empty=torch.empty,
        cuda=SimpleNamespace(current_device=lambda:2))
    class Work:
        def __init__(self,label,tensor,expected):self.label=label;self.tensor=tensor;self.expected=expected;self.done=False
        def is_completed(self):return self.done
        def wait(self):
            events.append(('wait',self.label))
            if self.label.startswith('recv'):self.tensor.fill_(self.expected)
            else:assert bool((self.tensor==self.expected).all()),'Output overwritten before send completed'
            self.done=True
    def recv(tensor,src):
        label='recv'+str(len(pending));pending.append(label)
        events.append(('recv',src));return Work(label,tensor,17+len(pending))
    def send(tensor,dst):
        events.append(('send',dst));return Work('send'+str(len(events)),tensor,tensor.clone())
    dist=SimpleNamespace(get_world_size=lambda:6,get_rank=lambda:2,irecv=recv,isend=send)
    messages=[dict(source=1,destination=0,start=0,end=3,producer=['B',0,1,0]),
        dict(source=0,destination=1,start=0,end=3,producer=['F',0,0,0]),
        dict(source=1,destination=0,start=0,end=2,producer=['B',1,1,0]),
        dict(source=0,destination=1,start=0,end=2,producer=['F',1,0,0])]
    program=[]
    for doc,length in ((0,3),(1,2)):
        program.extend([dict(kind='recv',message=2*doc,slot=0,peer_stage=1,peer=0,start=0,end=length),
            dict(kind='compute',task=['F',doc,0,0],phase='F',document=doc,start=0,end=length,
                input_slot=0,input_message=2*doc,output_slot=0),
            dict(kind='send',message=2*doc+1,slot=0,peer_stage=1,peer=0,start=0,end=length)])
    compiled=dict(gpus=[2,0,3,1,4,5],programs=[program,[],[],[],[],[]],messages=messages,input_slots=[1]*6,output_slots=[1]*6)
    return api,dist,compiled,events


def test_receive_wait_precedes_consumer_and_output_reuse_wait_precedes_overwrite():
    api,dist,compiled,events=fixture();runtime=m.Runtime(api,dist,compiled,0)
    def compute(row,incoming):
        events.append(('compute',row['document']))
        assert bool((incoming==18+row['document']).all())
        return incoming+row['document']+1
    report=runtime.execute(compute)
    assert report['sends']==report['receives']==report['computes']==2
    assert report['output_slot_reuses']==report['pending_send_reuses']==1
    assert report['fixed_buffer_bytes']==2*1024*5376*2
    assert report['all_logical_owners_closed'] and report['all_requests_joined_to_current_stream']
    assert events[:3]==[('recv',0),('wait','recv0'),('compute',0)]
    first_send_wait=next(i for i,event in enumerate(events) if event[0]=='wait' and event[1].startswith('send'))
    assert events[first_send_wait-1]==('compute',1) and events[first_send_wait+1]==('send',0)
    # Persistent buffers may be reused across passes after every old send is joined.
    runtime.execute(lambda row,incoming:incoming.clone())
    assert runtime.passes==2 and not runtime.inputs and not runtime.pending_sends


def test_wrong_peer_tail_or_message_owner_is_rejected_before_network_submission():
    for field,value in [('peer',5),('peer_stage',5),('end',4)]:
        api,dist,compiled,events=fixture();compiled['programs'][0][0][field]=value
        with pytest.raises(AssertionError):m.Runtime(api,dist,compiled,0).execute(lambda *args:None)
        assert not events
    api,dist,compiled,events=fixture();compiled['programs'][0][1]['input_message']=2
    with pytest.raises(AssertionError):m.Runtime(api,dist,compiled,0).execute(lambda *args:None)
    assert events==[('recv',0)]


def test_foreign_rank_and_outgoing_shape_are_rejected():
    api,dist,compiled,events=fixture();dist.get_rank=lambda:0
    with pytest.raises(AssertionError):m.Runtime(api,dist,compiled,0)
    dist.get_rank=lambda:2;runtime=m.Runtime(api,dist,compiled,0)
    with pytest.raises(AssertionError):runtime.execute(lambda row,incoming:incoming[:,:1])
