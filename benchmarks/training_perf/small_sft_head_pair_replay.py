"""Use the caller's current backward Q/K/V, retaining only peer Y/LSE."""
import inspect
import textwrap

import small_sft_head_pair_cohort as cohort


source = cohort.replace(inspect.getsource(cohort.native.HeadPair.backward), [
    ('if self.rank==2:', 'if self.source:', 1),
    ('payload=g[:,:,7:8].contiguous()', 'payload=t.stack([a[:,:,7:8] for a in (q,k,v,g)])', 1),
    ('remote=t.empty((3,*payload.shape),device=g.device,dtype=g.dtype)',
     'remote=t.empty((3,*payload.shape[1:]),device=g.device,dtype=g.dtype)', 1),
])
scope = {}
exec(compile(textwrap.dedent(source), __file__+':source-backward', 'exec'), scope)
source_backward = scope['backward']


class HeadPair(cohort.HeadPair):
    def forward(self, q, k, v):
        result = super().forward(q, k, v)
        if not self.source:
            _, _, remote_y, remote_lse = self.context
            self.context = remote_y, remote_lse
        return result

    def backward(self, g, q, k, v, y, lse):
        if self.source:
            return source_backward(self, g, q, k, v, y, lse)
        assert self.active and self.context is not None
        remote_y, remote_lse = self.context
        payload = self.torch.empty((4, 1, self.peer_length, 1, q.shape[-1]), device=q.device, dtype=q.dtype)
        received = self.receive(payload)
        result = self.own.backward(g, q, k, v, y, lse)
        received.wait()
        remote_q, remote_k, remote_v, remote_g = payload.unbind(0)
        gradients = self.partial.backward(remote_g, remote_q, remote_k, remote_v, remote_y, remote_lse)
        self.send(self.torch.stack(gradients)).wait()
        self.context = None
        self.active = False
        return result

    def receipt(self):
        return dict(**super().receipt(), backward_peer_inputs='current_Q_K_V_G', forward_peer_inputs_retained=False)
