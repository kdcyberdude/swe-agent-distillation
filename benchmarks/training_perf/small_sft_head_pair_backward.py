"""Keep native owner primals; offload one backward head with native owner Y/LSE."""
import inspect
import textwrap

import small_sft_head_pair_cohort as cohort


source = cohort.replace(inspect.getsource(cohort.native.HeadPair.backward), [
    ('if self.rank==2:', 'if self.source:', 1),
    ('payload=g[:,:,7:8].contiguous()', 'payload=t.stack([a[:,:,7:8] for a in (q,k,v,g)])', 1),
    ('sent=self.send(payload)', 'sent=[self.send(a) for a in (payload,y[:,:,7:8].contiguous(),lse[:,7:8].contiguous())]', 1),
    ('remote=t.empty((3,*payload.shape),device=g.device,dtype=g.dtype)',
     'remote=t.empty((3,*payload.shape[1:]),device=g.device,dtype=g.dtype)', 1),
    ('sent.wait();received.wait()', 'for work in sent:work.wait()\n            received.wait()', 1),
])
scope = {}
exec(compile(textwrap.dedent(source),__file__+':source-backward','exec'),scope)
source_backward = scope['backward']


class HeadPair(cohort.HeadPair):
    def forward(self,q,k,v):
        assert not self.active and self.context is None
        self.active = True
        return self.own.forward(q,k,v)

    def backward(self,g,q,k,v,y,lse):
        if self.source:return source_backward(self,g,q,k,v,y,lse)
        assert self.active and self.context is None
        length,dimension = self.peer_length,q.shape[-1]
        payload = self.torch.empty((4,1,length,1,dimension),device=q.device,dtype=q.dtype)
        peer_y = self.torch.empty((1,length,1,dimension),device=q.device,dtype=q.dtype)
        peer_lse = self.torch.empty((1,1,length),device=q.device,dtype=self.torch.float32)
        received = [self.receive(a) for a in (payload,peer_y,peer_lse)]
        result = self.own.backward(g,q,k,v,y,lse)
        for work in received:work.wait()
        peer_q,peer_k,peer_v,peer_g = payload.unbind(0)
        gradients = self.partial.backward(peer_g,peer_q,peer_k,peer_v,peer_y,peer_lse)
        self.send(self.torch.stack(gradients)).wait()
        self.active = False
        return result
