"""The three fixed workstation pairs, with independent document lengths."""
import inspect

from small_sft_cuda_ipc import Runtime
from small_sft_cuda_ipc_wire import Wire
import small_sft_head_pair as native
import small_sft_head_pair_host_relay as host


PAIRS = ((0, 2), (1, 3), (5, 4))
PARTNERS = {rank:peer for pair in PAIRS for rank, peer in (pair, pair[::-1])}


def replace(source, edits):
    changed = source
    for before, after, count in edits:
        assert changed.count(before) == count, before
        changed = changed.replace(before, after)
    inverse = changed
    for before, after, _ in reversed(edits):inverse = inverse.replace(after, before)
    assert inverse == source
    return changed


def original_source(source):
    return replace(source, [
        ('if rank not in (0,2):', 'if rank not in PARTNERS:', 1),
        ('self.peer = 0 if rank==2 else 2', 'self.peer = PARTNERS[rank]\n        self.source = rank in (2,3,4)', 1),
        ('if self.rank==2:', 'if self.source:', 2),
    ])


def own_first_source(source):
    return replace(source, [
        ('if self.rank == 2:', 'if self.source:', 2),
        ('(3, 1, length, 1, dimension)', '(3, 1, self.peer_length, 1, dimension)', 1),
    ])


scope = {**vars(native), 'PARTNERS':PARTNERS}
exec(compile(original_source(inspect.getsource(native.HeadPair)), __file__+':original', 'exec'), scope)
Original = scope['HeadPair']
scope = {**vars(host), 'Original':Original}
exec(compile(own_first_source(inspect.getsource(host.HeadPair)), __file__+':own-first', 'exec'), scope)
OwnFirst = scope['HeadPair']


class HeadPair(OwnFirst):
    def __init__(self, torch, dist, group, rank, own, partial, *, peer_length, host_group, close_group, cudart):
        Original.__init__(self, torch, dist, group, rank, own, partial)
        assert type(peer_length) is int and 0 < peer_length <= 32768
        assert dist.get_backend() == 'nccl'
        self.peer_length = peer_length
        self.wire = Wire(torch, dist, host_group, close_group, device=rank, peer=self.peer,
                         capacity=128*2**20, runtime=Runtime(cudart))

    def send(self, value):return self.wire.send(value)
    def receive(self, value):return self.wire.receive(value)
    def close(self):self.wire.close()

    def receipt(self):
        return dict(**self.wire.receipt(), peer=self.peer, source=self.source, peer_length=self.peer_length,
                    default_NCCL_world_preserved=self.dist.get_backend() == 'nccl',
                    active=self.active, receiver_context_live=self.context is not None)
