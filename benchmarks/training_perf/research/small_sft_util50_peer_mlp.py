"""Fixed six-rank frozen-MLP row exchange, preserving each document's weighted input VJP."""
from datetime import timedelta

PARTNERS = {0: 2, 1: 3, 2: 0, 3: 1, 4: 5, 5: 4}


class PeerMLP:
    def __init__(self, torch, dist, rank, rows):
        assert rank in PARTNERS and 0 < rows <= 16384
        self.torch, self.dist, self.rank, self.rows = torch, dist, rank, rows
        self.partner = PARTNERS[rank];self.source = rank in (2, 3, 4)
        self.inputs = {};self.bytes = 0;self.peak_bytes = 0
        self.saved = 0;self.reused = 0
        self.forwards = 0;self.backwards = 0
        self.group = None
        for pair in ([0, 2], [1, 3], [4, 5]):
            group = dist.new_group(ranks=pair, backend='nccl', timeout=timedelta(seconds=60))
            if rank in pair:self.group = group

    def receive(self, tensor):
        return self.dist.irecv(tensor, src=self.partner, group=self.group)

    def send(self, tensor):
        payload = tensor.detach().contiguous()
        return self.dist.isend(payload, dst=self.partner, group=self.group), payload

    def buffer(self, x):
        return self.torch.empty((1, self.rows, x.shape[-1]), device=x.device, dtype=x.dtype)

    def forward(self, module, x, run):
        assert x.shape[0] == 1 and x.shape[1] > self.rows and module not in self.inputs
        self.forwards += 1
        if self.source:
            outgoing = x[:, -self.rows:]
            send, payload = self.send(outgoing)
            tail = self.buffer(x);receive = self.receive(tail)
            head = run(module, x[:, :-self.rows])
            send.wait();receive.wait()
            return self.torch.cat((head, tail), dim=1)
        peer = self.buffer(x);receive = self.receive(peer)
        own = run(module, x)
        receive.wait()
        peer = peer.detach().requires_grad_(True)
        tail = run(module, peer)
        send, payload = self.send(tail);send.wait()
        self.inputs[module] = peer.detach()
        self.bytes += peer.numel()*peer.element_size();self.peak_bytes = max(self.peak_bytes, self.bytes)
        assert self.bytes <= 2*2**30
        self.saved += 1
        return own

    def backward(self, module, x, incoming, run):
        self.backwards += 1
        if self.source:
            send, payload = self.send(incoming[:, -self.rows:])
            tail = self.buffer(x);receive = self.receive(tail)
            head = run(module, x[:, :-self.rows], incoming[:, :-self.rows])
            send.wait();receive.wait()
            return self.torch.cat((head, tail), dim=1)
        peer = self.inputs.pop(module)
        gradient = self.buffer(peer);receive = self.receive(gradient)
        own = run(module, x, incoming)
        receive.wait()
        dx = run(module, peer, gradient)
        send, payload = self.send(dx);send.wait()
        self.bytes -= peer.numel()*peer.element_size();self.reused += 1
        return own

    def receipt(self):
        assert not self.inputs and self.bytes == 0 and self.saved == self.reused and self.forwards == self.backwards
        return dict(rank=self.rank, partner=self.partner, source=self.source, rows=self.rows,
                    saved=self.saved, reused=self.reused, bytes=self.bytes,
                    forwards=self.forwards, backwards=self.backwards,
                    peak_bytes=self.peak_bytes, max_bytes=2*2**30,
                    scope='Frozen positionwise MLP only; original documents/contexts/loss weights/LoRA/Adam retained. Input gradients return to their original owners; no new loss normalization.')
