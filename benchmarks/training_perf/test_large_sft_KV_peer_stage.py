from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_KV_peer_stage as module


def protocol_inputs(nonce,total,visit):
    inputs=[]
    for layer,k,v in [(41,2,3),(47,5,7)]:
        inputs.extend([torch.tensor([1,nonce,visit*60+layer,total,layer,0,0,0]),
            torch.full((1,1,total,512),k,dtype=torch.bfloat16),torch.full((1,1,total,512),v,dtype=torch.bfloat16)])
    for start,end in [(1024,1025),(0,1024)]:
        for layer in (47,41):
            inputs.extend([torch.tensor([2,nonce,visit*60+layer,start,end,0,0,0]),
                torch.full((1,8,end-start,512),layer,dtype=torch.bfloat16),
                torch.ones((1,end-start,8,512),dtype=torch.bfloat16)])
    return inputs


def test_interleaved_layers_keep_distinct_prefixes_and_pending_derivatives():
    inputs=protocol_inputs(17,1025,2);sent=[];calls=[]
    def recv(value,src):assert src==0;value.copy_(inputs.pop(0))
    def operation(torch,q,k,v,window,incoming,*,_state,_start,_end):
        calls.append((float(q[0,0,0,0]),float(k[0,0,0,0]),float(v[0,0,0,0]),_start,_end))
        _state[0].add_(k.float());_state[1].add_(v.float())
        return torch.zeros_like(q),*tuple(value[:,:,_start:_end].bfloat16() for value in _state)
    server=module.Server(torch,SimpleNamespace(recv=recv,send=lambda value,dst:sent.append(value.clone())),17,'cpu',operation)
    server.initialize(1025,2);server.block(1024,1025);server.block(0,1024)
    assert bool(server.states[41]['pending'][0].eq(4).all()) and bool(server.states[47]['pending'][0].eq(10).all())
    records=server.finish()
    assert not server.states and not inputs and len(sent)==12
    assert [x['case'] for x in records]==[161,167] and all(x['position']==0 and x['calls']==2 for x in records)
    assert calls==[(47,5,7,1024,1025),(41,2,3,1024,1025),(47,5,7,0,1024),(41,2,3,0,1024)]


def test_wrong_layer_generation_is_rejected_before_gradient_compute():
    inputs=protocol_inputs(17,1025,2);inputs[6][2]=161
    def recv(value,src):value.copy_(inputs.pop(0))
    server=module.Server(torch,SimpleNamespace(recv=recv,send=lambda *_:None),17,'cpu',lambda *_:pytest.fail('Must reject request first'))
    server.initialize(1025,2)
    with pytest.raises(AssertionError):server.block(1024,1025)
