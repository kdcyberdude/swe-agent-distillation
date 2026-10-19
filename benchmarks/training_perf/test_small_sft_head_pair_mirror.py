"""Real CPU attention values with delayed credits, epochs, and shared-KV guards."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event,Lock
from types import SimpleNamespace
import weakref

import pytest
import torch

from benchmarks.training_perf import small_sft_head_pair_mirror as candidate

torch.set_num_threads(1)


class Channel:
    def __init__(self):self.lock=Lock();self.messages={};self.sends={};self.receives={}
    def post(self,rank,send,value):
        counters=self.sends if send else self.receives
        sequence=counters.get(rank,0);counters[rank]=sequence+1
        key=(rank if send else candidate.cohort.PARTNERS[rank],sequence)
        with self.lock:
            row=self.messages.setdefault(key,dict(ready=Event(),done=Event()))
            field='source' if send else 'destination';assert field not in row
            row[field]=value
            if 'source' in row and 'destination' in row:row['ready'].set()
        owner=self
        class Request:
            def wait(self):
                assert row['ready'].wait(5),'Missing matching credit'
                with owner.lock:
                    if not row['done'].is_set():
                        a,b=row.pop('source'),row.pop('destination')
                        assert a.shape==b.shape and a.dtype==b.dtype
                        b.copy_(a);row['done'].set()
                assert row['done'].wait(5)
                return True
        return Request()


class Backend:
    def __init__(self,heads):self.heads=heads;self.forwards=self.backwards=0
    def probabilities(self,q,k,lse=None):
        score=q.float()@k.float().T
        mask=torch.arange(q.shape[0])[:,None]<torch.arange(k.shape[0])[None,:]
        score=score.masked_fill(mask,-torch.inf)
        return score.softmax(-1) if lse is None else (score-lse[:,None]).exp()
    def forward(self,q,k,v):
        assert self.heads==8 and q.shape[2]==8,'Peer forward arithmetic must remain absent'
        self.forwards+=1;ys=[];ls=[]
        for h in range(8):
            p=self.probabilities(q[0,:,h],k[0,:,h])
            ys.append((p.bfloat16().float()@v[0,:,h].float()).bfloat16())
            score=q[0,:,h].float()@k[0,:,h].float().T
            mask=torch.arange(q.shape[1])[:,None]<torch.arange(k.shape[1])[None,:]
            ls.append(score.masked_fill(mask,-torch.inf).logsumexp(-1))
        return torch.stack(ys).unsqueeze(0).transpose(1,2),torch.stack(ls).unsqueeze(0)
    def backward(self,g,q,k,v,y,lse):
        assert q.shape[2]==self.heads;self.backwards+=1;results=[[],[],[]]
        for h in range(self.heads):
            qq,kk,vv,gg,yy=[a[0,:,h].float() for a in (q,k,v,g,y)]
            p=self.probabilities(qq,kk,lse[0,h]);dp=gg@vv.T;delta=(gg*yy).sum(-1)
            ds=(p*(dp-delta[:,None])).bfloat16().float()
            for target,result in zip(results,(ds@kk,ds.T@qq,p.bfloat16().float().T@gg)):
                target.append(result.bfloat16())
        return tuple(torch.stack(a).unsqueeze(0).transpose(1,2) for a in results)


def document(tokens,layout):
    contexts=[];shared=None
    for index in range(7):
        q=torch.randn(1,tokens,8,512).bfloat16()/8
        if layout=='head_major':q=q.transpose(1,2).contiguous().transpose(1,2)
        if index<3:shared=tuple(torch.randn(1,tokens,1,512).bfloat16()/8 for _ in range(2))
        k,v=[a.expand_as(q) for a in shared]
        g=torch.randn_like(q)
        if index>=2:g[:,:-2].zero_()
        contexts.append((q,k,v,g))
    return contexts


def frame(rank,state,channel,own,partial,index):
    value=candidate.HeadPair.__new__(candidate.HeadPair)
    candidate.cohort.Original.__init__(value,torch,None,None,rank,own,partial)
    value.mirror,value.index,value.peer_length=state,index,state.peer_length
    value.send=lambda tensor:channel.post(rank,True,tensor)
    value.receive=lambda tensor:channel.post(rank,False,tensor)
    return value


@pytest.mark.parametrize('pair',candidate.cohort.PAIRS)
def test_two_epochs_native_primals_and_all_gradients(pair):
    receiver,source=pair
    channel=Channel();states={r:candidate.Mirror(torch,source=r==source,length=9 if r==source else 7,
        peer_length=7 if r==source else 9) for r in pair}
    owned={r:Backend(8) for r in pair};partial={r:Backend(7 if r==source else 1) for r in pair}
    for epoch in range(2):
        torch.manual_seed(912+epoch)
        docs={r:document(9 if r==source else 7,'BSHD' if epoch==0 else 'head_major') for r in pair}
        def run(rank):
            frames=[];primals=[]
            for index,(q,k,v,g) in enumerate(docs[rank]):
                value=frame(rank,states[rank],channel,owned[rank],partial[rank],index)
                y,lse=value.forward(q,k,v);expected=Backend(8).forward(q,k,v)
                assert all(torch.equal(a.view(torch.uint8),b.view(torch.uint8)) for a,b in zip((y,lse),expected))
                frames.append(value);primals.append((y,lse))
            for index in range(6,-1,-1):
                q,k,v,g=docs[rank][index];y,lse=primals[index]
                # Checkpoint replay may rebuild storage while preserving represented inputs.
                actual=frames[index].backward(g,q.clone(),k.clone(),v.clone(),y,lse)
                expected=Backend(8).backward(g,q,k,v,y,lse)
                assert all(torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)) for a,b in zip(actual,expected))
                assert all(a.stride()==b.stride() for a,b in zip(actual,expected))
                assert all(torch.equal(a.sum(2),b.sum(2)) for a,b in zip(actual[1:],expected[1:]))
                assert frames[index].context is None and not frames[index].active
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run,r) for r in pair]
            for future in futures:future.result(timeout=20)
    assert channel.sends=={receiver:14,source:56} and channel.receives=={receiver:56,source:14}
    assert all(row['done'].is_set() for row in channel.messages.values())
    assert partial[receiver].forwards==partial[source].forwards==owned[source].backwards==0
    assert partial[receiver].backwards==partial[source].backwards==owned[receiver].backwards==14
    for state in states.values():
        assert state.epochs==2 and state.forwards==state.backwards==14
        assert state.cache_bytes()==0 and not state.pending_requests
        state.close();assert state.closed
    assert states[receiver].KV_producers==6 and states[receiver].KV_reuses==8
    assert states[receiver].peak_cache_bytes==20*9*512*2+7*9*4
    assert not torch.cuda.is_initialized()


def test_reverse_order_and_epoch_boundary():
    state=candidate.Mirror(torch,source=True,length=9,peer_length=7)
    base=torch.zeros(1,9,1,512);shared=base.expand(1,9,8,512)
    for index in range(7):state.forward(index,shared,shared)
    with pytest.raises(AssertionError):state.backward(5)
    state.backward(6);state.consume(6)
    with pytest.raises(AssertionError):state.forward(0,shared,shared)
    for index in range(5,-1,-1):state.backward(index);state.consume(index)
    state.close()


@pytest.mark.parametrize('change',('storage','version'))
def test_shared_KV_guard(change):
    state=candidate.Mirror(torch,source=True,length=9,peer_length=7)
    base=torch.zeros(1,9,1,512);shared=base.expand(1,9,8,512)
    for index in range(3):state.forward(index,shared,shared)
    if change=='storage':shared=base.clone().expand_as(shared)
    else:base.add_(1)
    with pytest.raises(AssertionError,match='producer changed'):state.forward(3,shared,shared)
    with pytest.raises(AssertionError,match='Unconsumed'):state.close()
    assert state.closed and state.cache_bytes()==0


def test_unconsumed_close_releases_owned_cache():
    state=candidate.Mirror(torch,source=False,length=7,peer_length=9)
    state.forward(0,None,None)
    payload=torch.empty((3,1,9,1,512),dtype=torch.bfloat16)
    owner=weakref.ref(payload)
    state.frames[0]=SimpleNamespace(payload=payload,y=torch.empty_like(payload[0]),lse=torch.empty((1,1,9)))
    state.KV[0]=SimpleNamespace(k=payload[1],v=payload[2])
    del payload
    assert state.cache_bytes()>0 and owner() is not None
    with pytest.raises(AssertionError,match='Unconsumed'):state.close()
    assert state.closed and not state.frames and not state.KV and owner() is None


def test_source_VJP_and_native_head_order_unchanged():
    assert 'payload=g[:,:,7:8].contiguous()' in candidate.source
    for operation in ['local=self.partial.backward(g[:,:,:7]', 'parts=list(local)',
                      't.cat((a.transpose(1,2),remote[index].transpose(1,2)),1).transpose(1,2)']:
        assert operation in candidate.source and operation in candidate.parent.source
