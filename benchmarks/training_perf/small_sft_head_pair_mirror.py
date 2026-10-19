"""Mirror native owner primals during forward; retain the existing H7/H1 VJP."""
import textwrap
from types import SimpleNamespace

import small_sft_head_pair_cohort as cohort
import small_sft_head_pair_streamed as parent


source = cohort.replace(parent.source, [
    ('payload=t.stack([a[:,:,7:8] for a in (q,k,v,g)])',
     'payload=g[:,:,7:8].contiguous()',1),
    ('sent=[self.send(a) for a in (payload,y[:,:,7:8].contiguous(),lse[:,7:8].contiguous())]',
     'sent=[self.send(payload)]',1),
    ('remote=t.empty((3,*payload.shape[1:]),device=g.device,dtype=g.dtype)',
     'remote=t.empty((3,*payload.shape),device=g.device,dtype=g.dtype)',1),
])
scope = {}
exec(compile(textwrap.dedent(source),__file__+':source-G-only','exec'),scope)
source_backward = scope['backward']


class Mirror:
    """One fixed seven-global-layer epoch, shared by its seven frame objects."""
    def __init__(self,torch,*,source,length,peer_length):
        assert type(source) is bool and 0<length<=32768 and 0<peer_length<=32768
        self.torch,self.source,self.length,self.peer_length=torch,source,length,peer_length
        self.next_forward=self.next_backward=self.epochs=0
        self.forwards=self.backwards=self.KV_producers=self.KV_reuses=0
        self.frames,self.KV={},{}
        self.shared_signature=None
        self.pending_values,self.pending_requests=(),()
        self.peak_cache_bytes=self.peak_contexts=0
        self.stream=None
        self.closed=False

    def stream_guard(self):
        if self.torch.cuda.is_initialized():
            stream=self.torch.cuda.current_stream().cuda_stream
            if self.stream is None:self.stream=stream
            assert stream==self.stream,'One original caller stream per mirror required'

    def drain(self):
        for request in self.pending_requests:request.wait()
        self.pending_requests,self.pending_values=(),()

    def forward(self,index,k,v):
        assert not self.closed and index==self.next_forward<7 and self.next_backward==0
        self.stream_guard()
        if self.source:
            self.drain()
            # These are the original shared-KV views, before decoder replay.
            assert k.stride(2)==v.stride(2)==0
            signature=tuple((a.untyped_storage().data_ptr(),a.storage_offset(),tuple(a.shape),tuple(a.stride()),a._version) for a in (k,v))
            if index==2:self.shared_signature=signature
            if index>2:assert signature==self.shared_signature,'Native shared-KV producer changed'
        self.next_forward+=1;self.forwards+=1
        self.peak_contexts=max(self.peak_contexts,self.next_forward)

    def cache_bytes(self):
        stores={}
        for frame in self.frames.values():
            for value in (frame.payload,frame.y,frame.lse):
                storage=value.untyped_storage();stores[storage.data_ptr()]=storage.nbytes()
        for value in self.KV.values():
            for tensor in (value.k,value.v):
                storage=tensor.untyped_storage();stores[storage.data_ptr()]=storage.nbytes()
        return sum(stores.values())

    def backward(self,index):
        assert not self.closed and self.next_forward==7 and index==6-self.next_backward
        self.stream_guard()
        if self.source:self.drain()

    def consume(self,index):
        assert index==6-self.next_backward
        if not self.source:
            self.frames.pop(index)
            producer=min(index,2);entry=self.KV[producer];entry.remaining-=1
            assert entry.remaining>=0
            if entry.remaining==0:self.KV.pop(producer)
        self.next_backward+=1;self.backwards+=1
        if self.next_backward==7:
            assert not self.frames and not self.KV and not self.pending_requests
            self.next_forward=self.next_backward=0
            self.shared_signature=None;self.epochs+=1

    def close(self):
        try:self.drain()
        finally:
            abandoned=self.next_forward-self.next_backward
            self.frames.clear();self.KV.clear();self.closed=True
        assert abandoned==0 and self.forwards==self.backwards,'Unconsumed mirror epoch'

    def receipt(self):
        return dict(epochs=self.epochs,forwards=self.forwards,backwards=self.backwards,
            peak_contexts=self.peak_contexts,live_contexts=len(self.frames),live_KV=len(self.KV),
            KV_producers=self.KV_producers,KV_reuses=self.KV_reuses,
            peak_logical_cache_bytes=self.peak_cache_bytes,logical_cache_bytes=self.cache_bytes(),
            pending_source_sends=len(self.pending_requests),closed=self.closed,
            scope='Logical ownership only; physical Torch reserved plus existing IPC/VMM peaks still require original quotas.')


class HeadPair(parent.HeadPair):
    def forward(self,q,k,v):
        assert not self.active and self.context is None
        assert q.shape==k.shape==v.shape and tuple(q.shape[2:])==(8,512) and q.shape[0]==1
        assert q.shape[1]==self.mirror.length and q.dtype==k.dtype==v.dtype==self.torch.bfloat16
        self.mirror.forward(self.index,k,v)
        self.active=True;t=self.torch
        if self.source:
            values=(q,k,v) if self.index<3 else (q,)
            payload=t.stack([a[:,:,7:8] for a in values])
            sent=self.send(payload)
            y,lse=self.own.forward(q,k,v)
            sent.wait();del payload
            values=(y[:,:,7:8].contiguous(),lse[:,7:8].contiguous())
            self.mirror.pending_values=values
            self.mirror.pending_requests=tuple(self.send(a) for a in values)
            return y,lse
        shape=(1,self.peer_length,1,q.shape[-1])
        payload=t.empty((3 if self.index<3 else 1,*shape),device=q.device,dtype=q.dtype)
        peer_y=t.empty(shape,device=q.device,dtype=q.dtype)
        peer_lse=t.empty((1,1,self.peer_length),device=q.device,dtype=t.float32)
        received=[self.receive(a) for a in (payload,peer_y,peer_lse)]
        producer=min(self.index,2)
        if self.index<3:
            self.mirror.KV[producer]=SimpleNamespace(k=payload[1],v=payload[2],ready=received[0],
                remaining=5 if self.index==2 else 1)
            self.mirror.KV_producers+=1
        else:self.mirror.KV_reuses+=1
        entry=self.mirror.KV[producer]
        self.context=SimpleNamespace(payload=payload,q=payload[0],k=entry.k,v=entry.v,
            y=peer_y,lse=peer_lse,requests=received,KV_ready=entry.ready)
        self.mirror.frames[self.index]=self.context
        self.mirror.peak_cache_bytes=max(self.mirror.peak_cache_bytes,self.mirror.cache_bytes())
        # Static receives progress independently; they are consumed in backward.
        return self.own.forward(q,k,v)

    def backward(self,g,q,k,v,y,lse):
        assert self.active
        self.mirror.backward(self.index)
        if self.source:
            result=source_backward(self,g,q,k,v,y,lse)
            self.mirror.consume(self.index)
            return result
        assert self.context is not None
        frame=self.context
        remote_g=self.torch.empty_like(frame.q)
        received=self.receive(remote_g)
        result=self.own.backward(g,q,k,v,y,lse)
        frame.KV_ready.wait()
        for request in frame.requests:request.wait()
        received.wait()
        gradients=self.partial.backward(remote_g,frame.q,frame.k,frame.v,frame.y,frame.lse)
        self.send(self.torch.stack(gradients)).wait()
        self.context=None;self.active=False
        self.mirror.consume(self.index)
        return result
