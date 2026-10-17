from types import SimpleNamespace

import torch

from benchmarks.training_perf import large_sft_KV_peer_service as module


def test_source_sends_before_local_work_and_receives_after_it():
    calls=[];q=torch.zeros((1,32,3,512),dtype=torch.bfloat16)
    k=torch.zeros((1,4,5,512),dtype=torch.bfloat16);incoming=q.transpose(1,2)
    pending=tuple(torch.zeros_like(k,dtype=torch.float32) for _ in range(2))
    def start(q,incoming,start,end):calls.append(('send',q.shape[1],incoming.shape[2],start,end))
    def local(torch,q,k,v,window,incoming,*,_state,_start,_end):
        calls.append(('local',q.shape[1],k.shape[1]));_state[0].fill_(9)
        return torch.full_like(q,2),*(torch.full((1,3,3,512),2,dtype=torch.bfloat16) for _ in range(2))
    def finish():
        assert calls[-1][0]=='local';calls.append(('receive',))
        return torch.ones((1,8,3,512),dtype=torch.bfloat16),*(torch.ones((1,1,3,512),dtype=torch.bfloat16) for _ in range(2))
    operation=module.async_split(torch,local,SimpleNamespace(start=start,finish=finish))
    result=operation(torch,q,k,k,None,incoming,_state=pending,_start=2,_end=5)
    assert calls==[('send',8,8,2,5),('local',24,3),('receive',)]
    assert all(torch.equal(x[:,:1],torch.ones_like(x[:,:1])) for x in result)
    assert all(torch.equal(x[:,8:] if i==0 else x[:,1:],torch.full_like(x[:,8:] if i==0 else x[:,1:],2)) for i,x in enumerate(result))
    assert not bool(pending[0][:,:1].count_nonzero()) and bool(pending[0][:,1:].eq(9).all())
    assert operation.ledger['calls']==1 and operation.ledger['tokens']==3


def test_provider_changes_only_the_partition_callback():
    service=object();bound=module.provider(service)
    assert bound.__code__.co_code==module.partition.provider.__code__.co_code
    assert bound.__globals__['_partition_step'].__closure__[0].cell_contents is service
