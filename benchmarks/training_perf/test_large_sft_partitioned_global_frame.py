import torch

from benchmarks.training_perf import large_sft_partitioned_global_frame as module


def test_partition_matches_full_grouped_derivative_and_pending_across_reverse_blocks():
    generator=torch.Generator().manual_seed(817)
    q=torch.randn((1,32,5,512),generator=generator,dtype=torch.bfloat16)*.03
    k=torch.randn((1,4,5,512),generator=generator,dtype=torch.bfloat16)*.04
    v=torch.randn(k.shape,generator=generator,dtype=torch.bfloat16)*.5
    incoming=torch.randn((1,5,32,512),generator=generator,dtype=torch.bfloat16)*.02
    originals=[x.clone() for x in (q,k,v,incoming)]
    calls=[]
    def mathematical_step(torch,q,k,v,window,incoming,*,_state,_start,_end):
        calls.append((q.shape[1],k.shape[1],_start,_end))
        heads=k.shape[1];groups=q.shape[1]//heads;length=q.shape[2]
        with torch.enable_grad():
            tq=q.detach().double().requires_grad_();tk=k.detach().double().requires_grad_();tv=v.detach().double().requires_grad_()
            queries=tq.reshape(1,heads,groups,length,512)
            logits=queries@tk[:,:,None].transpose(-1,-2)
            legal=torch.arange(k.shape[2])[None,:]<=torch.arange(_start,_end)[:,None]
            probability=logits.masked_fill(~legal,float('-inf')).softmax(-1)
            output=(probability@tv[:,:,None]).reshape(1,q.shape[1],length,512).transpose(1,2)
            dq,dk,dv=torch.autograd.grad(output,(tq,tk,tv),incoming.double())
        _state[0].add_(dk.float());_state[1].add_(dv.float())
        return dq.bfloat16(),_state[0][:,:,_start:_end].bfloat16(),_state[1][:,:,_start:_end].bfloat16()
    split=module.split_step(torch,mathematical_step,mathematical_step)
    complete=tuple(torch.zeros_like(k,dtype=torch.float32) for _ in range(2))
    partitioned=tuple(torch.zeros_like(k,dtype=torch.float32) for _ in range(2))
    for start,end in [(3,5),(0,3)]:
        args=(torch,q[:,:,start:end],k,v,None,incoming[:,start:end])
        expected=mathematical_step(*args,_state=complete,_start=start,_end=end)
        actual=split(*args,_state=partitioned,_start=start,_end=end)
        assert all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip(expected,actual))
        assert all(torch.equal(x,y) for x,y in zip(complete,partitioned))
    assert calls==[(32,4,3,5),(8,1,3,5),(24,3,3,5),(32,4,0,3),(8,1,0,3),(24,3,0,3)]
    assert split.ledger['calls']==2 and split.ledger['tokens']==5
    assert all(torch.equal(a,b) for a,b in zip(originals,(q,k,v,incoming)))


def test_native_forward_and_control_survive_exact_source_inverse():
    original=module.parent.provider_source();changed=module.source()
    for before,after in reversed(module.SEAMS):changed=changed.replace(after,before,1)
    assert changed==original
    assert module.provider.__globals__['_partition_step'] is module.split_step
    source=module.source()
    assert 'control=state()' in source and 'stream=current.ownership.State(torch,cursor,total,(1,2,3),32140)' in source
    assert 'self.context=stream.compute(total,3)' in source
