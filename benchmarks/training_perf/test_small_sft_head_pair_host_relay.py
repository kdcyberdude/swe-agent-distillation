"""Byte routing, event order, receiver scheduling and pinned-buffer leases."""
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import inspect
from queue import Queue
from threading import Event as CPUEvent, local
from types import SimpleNamespace

import pytest
import torch

import small_sft_head_pair_host_relay as candidate
import small_sft_head_pair_host_relay_probe as probe


def setup(monkeypatch):
    state, events, queues, transfers = local(), [], {}, []
    class Stream:
        def __init__(self, device):self.device = device
        def wait_event(self, event):
            assert event.recorded
            events.append(('join', self.device, event))
    defaults = {rank:Stream(rank) for rank in (0, 2)}
    class Event:
        def __init__(self):self.recorded = False
        def record(self, stream):
            self.recorded = True
            events.append(('record', stream.device, self))
        def synchronize(self):
            assert self.recorded
            events.append(('sync', self))
    def current(device):return getattr(state, 'streams', {}).get(device, defaults[device])
    @contextmanager
    def stream(value):
        previous = getattr(state, 'streams', {})
        state.streams = {**previous, value.device:value}
        try:yield
        finally:state.streams = previous
    def empty(shape, **kwargs):
        kwargs.pop('pin_memory', None)
        return torch.empty(shape, **kwargs)
    api = SimpleNamespace(empty=empty, empty_like=torch.empty_like, cat=torch.cat, stack=torch.stack,
        float32=torch.float32, uint8=torch.uint8,
        cuda=SimpleNamespace(Stream=lambda device:Stream(device), Event=Event, current_stream=current,
            stream=stream, set_device=lambda rank:None))
    monkeypatch.setattr(torch.Tensor, 'is_pinned', lambda self:True)
    host_group, nccl_group = object(), object()
    def mailbox(src, dst, tag):return queues.setdefault((src, dst, tag), Queue())
    class Dist:
        def __init__(self, rank):self.rank = rank
        def get_backend(self, group=None):return 'gloo' if group is host_group else 'nccl'
        def isend(self, value, *, dst, group, tag):
            assert group is host_group and value.device.type == 'cpu' and value.dtype == torch.uint8
            done = CPUEvent()
            transfers.append((self.rank, dst, tag, value.numel()))
            mailbox(self.rank, dst, tag).put((value.clone(), done))
            return SimpleNamespace(wait=lambda:done.wait(3))
        def irecv(self, value, *, src, group, tag):
            assert group is host_group and value.device.type == 'cpu' and value.dtype == torch.uint8
            def wait():
                payload, done = mailbox(src, self.rank, tag).get(timeout=3)
                value.copy_(payload)
                done.set()
                return True
            return SimpleNamespace(wait=wait)
    order = []
    class Math:
        def __init__(self, rank, remote):self.rank, self.remote = rank, remote
        def forward(self, q, k, v):
            if self.rank == 0:order.append('remote_forward' if self.remote else 'own_forward')
            return q+2*k+3*v, q.float().sum(-1).transpose(1, 2).contiguous()
        def backward(self, g, *args):
            if self.rank == 0:order.append('remote_backward' if self.remote else 'own_backward')
            return g.clone(), g*2, g*3
    pairs = {rank:candidate.HeadPair(api, Dist(rank), nccl_group, rank, Math(rank, False), Math(rank, True),
                                     host_group=host_group) for rank in (0, 2)}
    return pairs, events, transfers, order


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float64])
def test_three_passes_route_exact_full_results_before_safe_slot_reuse(monkeypatch, dtype):
    pairs, events, transfers, order = setup(monkeypatch)
    torch.manual_seed(285)
    inputs = {rank:(torch.randn(1, 7, 8, 4, dtype=dtype),
        *[torch.randn(1, 7, 1, 4, dtype=dtype).expand(1, 7, 8, 4) for _ in range(2)],
        torch.randn(1, 7, 8, 4, dtype=dtype)) for rank in (0, 2)}
    def run(rank):
        pair = pairs[rank]
        q, k, v, incoming = inputs[rank]
        for _ in range(3):
            y, lse = pair.forward(q, k, v)
            gradients = pair.backward(incoming, q, k, v, y, lse)
            assert torch.equal(y, q+2*k+3*v)
            assert torch.equal(lse, q.float().sum(-1).transpose(1, 2))
            assert all(torch.equal(a, b) for a, b in zip(gradients, (incoming, incoming*2, incoming*3)))
            if rank == 2:assert all(value.transpose(1, 2).is_contiguous() for value in gradients)
        pair.close()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, (0, 2)))
    finally:
        for pair in pairs.values():
            if not pair.closed:pair.close()
    assert order == ['own_forward', 'remote_forward', 'own_backward', 'remote_backward']*3
    assert sorted(tag for src, dst, tag, size in transfers if src == 0) == list(range(9))
    assert sorted(tag for src, dst, tag, size in transfers if src == 2) == list(range(6))
    for rank, pair in pairs.items():
        report = pair.receipt()
        assert report['progress_workers_closed'] and report['pinned_host_current_bytes'] == 0
        assert report['sends'] == report['completed_sends'] == (9 if rank == 0 else 6)
        assert report['receives'] == report['completed_receives'] == (6 if rank == 0 else 9)
        assert not report['active'] and not report['receiver_context_live']
    assert any(row[0] == 'sync' for row in events) and any(row[0] == 'join' for row in events)
    source = probe.rewrite(inspect.getsource(probe.parent.main))
    compile(source, 'host-relay-private-probe', 'exec')
    assert source.count('range(21)') == 2 and 'try:pair.close()' in source
    assert not torch.cuda.is_initialized()


def test_send_host_slot_cannot_be_reused_until_the_reader_completes(monkeypatch):
    pairs, _, _, _ = setup(monkeypatch)
    value, target = torch.randn(1, 7, 1, 4), torch.empty(1, 7, 1, 4)
    sent = pairs[2].send(value)
    with pytest.raises(AssertionError, match='send still leased'):
        pairs[2].send(value)
    assert pairs[0].receive(target).wait() and sent.wait()
    assert torch.equal(value, target)
    for pair in pairs.values():pair.close()


def test_receive_worker_failure_surfaces_and_progress_workers_retire(monkeypatch):
    pairs, _, _, _ = setup(monkeypatch)
    def fail(*args, **kwargs):raise ValueError('first local CPU receive')
    pairs[0].dist.irecv = fail
    received = pairs[0].receive(torch.empty(1, 7, 1, 4))
    with pytest.raises(ValueError, match='first local CPU receive'):received.wait()
    drained = []
    later = Future()
    later.set_result(SimpleNamespace(synchronize=lambda:drained.append(True)))
    pairs[0].requests.append(later)
    with pytest.raises(ValueError, match='first local CPU receive'):pairs[0].close()
    pairs[2].close()
    assert drained == [True], 'Later completed DMA events must drain even after an earlier request failed'
    assert all(pair.closed and pair.receipt()['pinned_host_current_bytes'] == 0 for pair in pairs.values())
