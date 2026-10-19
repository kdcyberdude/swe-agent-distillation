"""Qualified own-first H7/H1 arithmetic with direct GPU IPC byte transport."""
from small_sft_cuda_ipc import Runtime
from small_sft_cuda_ipc_wire import Wire
from small_sft_head_pair import HeadPair as Original
from small_sft_head_pair_host_relay import HeadPair as OwnFirst


class HeadPair(OwnFirst):
    def __init__(self, torch, dist, group, rank, own, partial, *, host_group, close_group, cudart):
        Original.__init__(self, torch, dist, group, rank, own, partial)
        assert dist.get_backend() == 'nccl'
        self.wire = Wire(torch, dist, host_group, close_group, device=rank, peer=self.peer,
                         capacity=128*2**20, runtime=Runtime(cudart))

    def send(self, value):return self.wire.send(value)
    def receive(self, value):return self.wire.receive(value)
    def close(self):self.wire.close()

    def receipt(self):
        return dict(**self.wire.receipt(), default_NCCL_world_preserved=self.dist.get_backend() == 'nccl',
                    active=self.active, receiver_context_live=self.context is not None)
