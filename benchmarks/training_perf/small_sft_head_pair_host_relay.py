"""Pinned CPU-byte relay for the qualified H7/H1 compute, receiver own work first."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from small_sft_head_pair import HeadPair as Original


POLICY = 'pinned_Gloo_bytes_copy_streams_receiver_own_first'


class Request:
    def __init__(self, owner, future, receive):
        self.owner, self.future, self.receive = owner, future, receive

    def wait(self):
        event = self.future.result()
        if self.receive:
            self.owner.torch.cuda.current_stream(self.owner.rank).wait_event(event)
        return True


class HeadPair(Original):
    def __init__(self, torch, dist, group, rank, own, partial, *, host_group):
        super().__init__(torch, dist, group, rank, own, partial)
        assert dist.get_backend() == 'nccl' and dist.get_backend(host_group) == 'gloo'
        self.host_group = host_group
        self.submission_lock = Lock()
        self.send_stream, self.recv_stream = [torch.cuda.Stream(device=rank) for _ in range(2)]
        self.host_sends, self.host_recvs, self.input_done, self.send_leases = {}, {}, {}, {}
        self.requests = []
        self.sent = self.received = self.completed_send = self.completed_recv = 0
        self.peak_host_bytes = 0
        self.closed = False
        initialize = lambda: torch.cuda.set_device(rank)
        self.send_pool = ThreadPoolExecutor(max_workers=1, initializer=initialize)
        self.recv_pool = ThreadPoolExecutor(max_workers=1, initializer=initialize)

    def event(self):
        event = self.torch.cuda.Event()
        event.record(self.torch.cuda.current_stream(self.rank))
        return event

    def buffer(self, table, value):
        key = (tuple(value.shape), value.dtype)
        if key not in table:
            table[key] = self.torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
            assert table[key].is_pinned() and table[key].is_contiguous()
            total = sum(x.numel()*x.element_size() for bank in (self.host_sends, self.host_recvs) for x in bank.values())
            self.peak_host_bytes = max(self.peak_host_bytes, total)
            assert total <= 320*2**20, 'Bounded pair pinned-host storage required'
        return key, table[key]

    def send(self, value):
        assert not self.closed
        key, host = self.buffer(self.host_sends, value)
        previous = self.send_leases.get(key)
        assert previous is None or previous.done(), 'Pinned send still leased'
        produced, tag = self.event(), self.sent
        assert tag < 2**31
        self.sent += 1
        def send():
            with self.torch.cuda.stream(self.send_stream):
                self.send_stream.wait_event(produced)
                host.copy_(value, non_blocking=True)
                done = self.event()
            done.synchronize()
            with self.submission_lock:
                request = self.dist.isend(host.view(self.torch.uint8), dst=self.peer, group=self.host_group, tag=tag)
            assert request.wait()
            self.completed_send += 1
            return done
        future = self.send_pool.submit(send)
        self.send_leases[key] = future
        self.requests.append(future)
        return Request(self, future, False)

    def receive(self, value):
        assert not self.closed
        key, host = self.buffer(self.host_recvs, value)
        consumer, tag = self.event(), self.received
        assert tag < 2**31
        self.received += 1
        def receive():
            # Read inside this serial worker so an earlier queued receive has
            # recorded its H2D event before pinned-buffer reuse is considered.
            previous = self.input_done.get(key)
            if previous is not None:
                previous.synchronize()
            with self.submission_lock:
                request = self.dist.irecv(host.view(self.torch.uint8), src=self.peer, group=self.host_group, tag=tag)
            assert request.wait()
            with self.torch.cuda.stream(self.recv_stream):
                self.recv_stream.wait_event(consumer)
                value.copy_(host, non_blocking=True)
                done = self.event()
            self.input_done[key] = done
            self.completed_recv += 1
            return done
        future = self.recv_pool.submit(receive)
        self.requests.append(future)
        return Request(self, future, True)

    def forward(self, q, k, v):
        if self.rank == 2:
            return super().forward(q, k, v)
        assert not self.active and self.context is None
        self.active = True
        _, length, heads, dimension = q.shape
        assert heads == 8 and q.shape == k.shape == v.shape
        payload = self.torch.empty((3, 1, length, 1, dimension), device=q.device, dtype=q.dtype)
        received = self.receive(payload)
        y, lse = self.own.forward(q, k, v)
        received.wait()
        inputs = tuple(payload.unbind(0))
        remote_y, remote_lse = self.partial.forward(*inputs)
        sent = [self.send(value) for value in (remote_y, remote_lse)]
        for request in sent:
            request.wait()
        self.context = payload, inputs, remote_y, remote_lse
        return y, lse

    def backward(self, g, q, k, v, y, lse):
        if self.rank == 2:
            return super().backward(g, q, k, v, y, lse)
        assert self.active and self.context is not None
        payload, inputs, remote_y, remote_lse = self.context
        remote_g = self.torch.empty_like(inputs[0])
        received = self.receive(remote_g)
        result = self.own.backward(g, q, k, v, y, lse)
        received.wait()
        gradients = self.partial.backward(remote_g, *inputs, remote_y, remote_lse)
        self.send(self.torch.stack(gradients)).wait()
        self.context = None
        self.active = False
        return result

    def close(self):
        try:
            self.send_pool.shutdown(wait=True)
            self.recv_pool.shutdown(wait=True)
            failure = None
            for future in self.requests:
                try:
                    future.result().synchronize()
                except Exception as error:
                    if failure is None:failure = error
            if failure is not None:raise failure
        finally:
            self.host_sends.clear()
            self.host_recvs.clear()
            self.input_done.clear()
            self.send_leases.clear()
            self.requests.clear()
            self.closed = True

    def receipt(self):
        return dict(policy=POLICY, sends=self.sent, receives=self.received,
                    completed_sends=self.completed_send, completed_receives=self.completed_recv,
                    pinned_host_peak_bytes=self.peak_host_bytes,
                    pinned_host_current_bytes=sum(x.numel()*x.element_size() for bank in (self.host_sends, self.host_recvs) for x in bank.values()),
                    progress_workers_closed=self.closed, default_NCCL_world_preserved=self.dist.get_backend() == 'nccl',
                    active=self.active, receiver_context_live=self.context is not None)
