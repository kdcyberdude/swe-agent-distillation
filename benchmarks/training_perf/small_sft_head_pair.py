"""One-head peer execution with complete per-head BF16 outputs and gradients.

The pair is physical GPU2 (source) and GPU0 (receiver), under the original
six-GPU lease/visibility. Only this operation component is implemented here.
"""


class HeadPair:
    def __init__(self,torch,dist,group,rank,own,partial):
        if rank not in (0,2):
            raise ValueError('The explicitly leased physical0/2 pair is required')
        self.torch,self.dist,self.group,self.rank = torch,dist,group,rank
        self.own,self.partial = own,partial
        self.peer = 0 if rank==2 else 2
        self.context = None
        self.active = False

    def send(self,tensor):
        return self.dist.isend(tensor,dst=self.peer,group=self.group)

    def receive(self,tensor):
        return self.dist.irecv(tensor,src=self.peer,group=self.group)

    def forward(self,q,k,v):
        if self.active:
            raise RuntimeError('Peer attention forward context not consumed')
        self.active = True
        t = self.torch
        _,length,heads,dimension = q.shape
        assert heads==8 and q.shape==k.shape==v.shape
        if self.rank==2:
            payload=t.stack([a[:,:,7:8] for a in (q,k,v)])
            sent=self.send(payload)
            remote_y=t.empty((1,length,1,dimension),device=q.device,dtype=q.dtype)
            remote_lse=t.empty((1,1,length),device=q.device,dtype=t.float32)
            received=[self.receive(a) for a in (remote_y,remote_lse)]
            y,lse=self.partial.forward(*[a[:,:,:7] for a in (q,k,v)])
            sent.wait()
            for work in received:work.wait()
            return t.cat((y,remote_y),2),t.cat((lse,remote_lse),1)
        payload=t.empty((3,1,length,1,dimension),device=q.device,dtype=q.dtype)
        self.receive(payload).wait()
        inputs=tuple(payload.unbind(0))
        remote_y,remote_lse=self.partial.forward(*inputs)
        sent=[self.send(a) for a in (remote_y,remote_lse)]
        y,lse=self.own.forward(q,k,v)
        for work in sent:work.wait()
        # The backing receive tensor owns all three input views until VJP.
        self.context=(payload,inputs,remote_y,remote_lse)
        return y,lse

    def backward(self,g,q,k,v,y,lse):
        if not self.active:
            raise RuntimeError('Missing peer attention forward')
        t=self.torch
        if self.rank==2:
            payload=g[:,:,7:8].contiguous()
            sent=self.send(payload)
            remote=t.empty((3,*payload.shape),device=g.device,dtype=g.dtype)
            received=self.receive(remote)
            local=self.partial.backward(g[:,:,:7],*[a[:,:,:7] for a in (q,k,v,y)],lse[:,:7])
            sent.wait();received.wait()
            # Native VJP returns head-major backing storage transposed to
            # [B,T,H,D]. Retain its strides for the existing HF head reduction.
            result=tuple(t.cat((a.transpose(1,2),b.transpose(1,2)),1).transpose(1,2)
                         for a,b in zip(local,remote.unbind(0)))
        else:
            if self.context is None:
                raise RuntimeError('Missing receiver-owned Q/K/V context')
            payload,inputs,remote_y,remote_lse=self.context
            remote_g=t.empty_like(inputs[0])
            self.receive(remote_g).wait()
            gradients=self.partial.backward(remote_g,*inputs,remote_y,remote_lse)
            returned=t.stack(gradients)
            sent=self.send(returned)
            result=self.own.backward(g,q,k,v,y,lse)
            sent.wait()
            self.context=None
        self.active=False
        return result
