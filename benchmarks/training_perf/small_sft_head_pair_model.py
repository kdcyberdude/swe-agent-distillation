"""Seven checkpointed attention contexts sharing one IPC slot and scratch arena."""
from contextlib import contextmanager
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

from small_sft_cuda_ipc import Runtime
from small_sft_cuda_ipc_wire import Wire
import small_sft_gradient_layout as provider
import small_sft_head_pair_cohort as cohort
from small_sft_head_pair_replay import HeadPair
import small_sft_partial_heads as partial


FORWARD = 'small_sft::global_stream_forward'
BACKWARD = 'small_sft::global_bmm_backward'


class SharedArena:
    def __init__(self, base):
        self.base, self.max_length, self.calls, self.shapes = base, None, 0, {}

    def get(self, torch, key, shape, dtype, *, zero=False):
        assert self.max_length is not None and key in ('scratch', 'dk', 'dv')
        if key == 'scratch':
            assert len(shape) == 4 and shape[0] == 2 and shape[2] == 2048 and dtype == torch.bfloat16
            axis = 3
        else:
            assert len(shape) == 3 and shape[2] == 512 and dtype == torch.float32
            axis = 1
        assert 0 < shape[axis] <= self.max_length
        maximum = list(shape)
        maximum[axis] = self.max_length
        value = self.base.get(torch, key, tuple(maximum), dtype)
        result = value.view(-1)[:math.prod(shape)].view(shape)
        if zero:result.zero_()
        self.calls += 1
        self.shapes[key] = maximum
        return result


class Router:
    def __init__(self, torch, arena, rank):
        assert rank in cohort.PARTNERS
        self.torch, self.rank, self.arena = torch, rank, SharedArena(arena)
        self.bodies, self.stack, self.wire = {}, [], None
        self.forwards = self.backwards = self.peak_contexts = self.abandoned_contexts = 0
        self.closed = False

    def register(self, name, body, **kwargs):
        assert name in (FORWARD, BACKWARD) and name not in self.bodies
        self.bodies[name] = body
        routed = self.forward if name == FORWARD else self.backward
        return self.torch.library.custom_op(name, routed, **kwargs)

    def initialize(self, length):
        import torch.distributed as dist
        from gpu_queue import UUIDS
        assert dist.is_initialized() and dist.get_backend() == 'nccl' and dist.get_world_size() == 6
        assert os.environ['CUDA_VISIBLE_DEVICES'].split(',') == [UUIDS[i] for i in range(6)]
        assert self.torch.cuda.current_device() == dist.get_rank() == self.rank
        for receiver, source in cohort.PAIRS:
            ranks = sorted((receiver, source))
            data = dist.new_group(ranks, backend='gloo', timeout=timedelta(seconds=30))
            close = dist.new_group(ranks, backend='gloo', timeout=timedelta(seconds=45))
            if self.rank in ranks:data_group, close_group = data, close
        peer = cohort.PARTNERS[self.rank]
        assert self.torch.cuda.can_device_access_peer(self.rank, peer)
        descriptors = [None, None]
        dist.all_gather_object(descriptors, dict(rank=self.rank, length=length), group=data_group)
        remote, = [row for row in descriptors if row['rank'] == peer]
        self.length, self.peer_length = length, remote['length']
        assert 0 < self.length <= 32768 and 0 < self.peer_length <= 32768
        self.arena.max_length = max(self.length, self.peer_length)
        library = Path(self.torch.__file__).parents[1]/'nvidia/cu13/lib/libcudart.so.13'
        self.wire = Wire(self.torch, dist, data_group, close_group, device=self.rank, peer=peer,
                         capacity=128*2**20, runtime=Runtime(library))
        self.dist = dist
        self.partial = partial.build(self.torch, heads=7 if self.rank in (2,3,4) else 1, arena=self.arena)

    def forward(self, q, k, v):
        assert not self.closed and len(self.stack) < 7 and q.shape == k.shape == v.shape
        assert q.shape[0] == 1 and tuple(q.shape[2:]) == (8, 512)
        if self.wire is None:self.initialize(q.shape[1])
        assert q.shape[1] == self.length and set(self.bodies) == {FORWARD, BACKWARD}
        frame = HeadPair.__new__(HeadPair)
        own = SimpleNamespace(forward=self.bodies[FORWARD], backward=self.bodies[BACKWARD])
        cohort.Original.__init__(frame, self.torch, self.dist, None, self.rank, own, self.partial)
        frame.peer_length, frame.wire = self.peer_length, self.wire
        y, lse = frame.forward(q, k, v)
        self.stack.append((frame, y, lse))
        self.forwards += 1
        self.peak_contexts = max(self.peak_contexts, len(self.stack))
        return y, lse

    def backward(self, incoming, q, k, v, y, lse):
        assert not self.closed and self.stack, 'Missing peer attention forward context'
        frame, saved_y, saved_lse = self.stack[-1]
        assert y.data_ptr() == saved_y.data_ptr() and lse.data_ptr() == saved_lse.data_ptr(), 'Peer attention backward order changed'
        assert q.shape == k.shape == v.shape == y.shape == incoming.shape
        gradients = frame.backward(incoming, q, k, v, y, lse)
        assert not frame.active and frame.context is None
        self.stack.pop()
        self.backwards += 1
        return gradients

    def close(self):
        assert not self.closed
        try:
            if self.wire is not None:self.wire.close()
        finally:
            self.abandoned_contexts = len(self.stack)
            self.stack.clear()
            self.closed = True
        assert self.abandoned_contexts == 0 and self.forwards == self.backwards and self.forwards%7 == 0, 'Unconsumed peer attention contexts'

    def receipt(self):
        return dict(rank=self.rank, constructed=True, forwards=self.forwards, backwards=self.backwards,
            peak_contexts=self.peak_contexts, live_contexts=len(self.stack), abandoned_contexts=self.abandoned_contexts,
            closed=self.closed, own_length=getattr(self, 'length', None), peer_length=getattr(self, 'peer_length', None),
            scratch_max_length=self.arena.max_length, scratch_calls=self.arena.calls, scratch_shapes=self.arena.shapes,
            partial_provider=None if not hasattr(self, 'partial') else self.partial.proof,
            wire=None if self.wire is None else self.wire.receipt())


@contextmanager
def binding(torch, *, output):
    original = provider.build
    original_destroy = torch.distributed.destroy_process_group
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    router = None
    state = dict(rank=rank, constructed=False, passed=False)
    state['default_group_destroy_calls'] = 0
    state['closed_before_default_group_destroy'] = False
    def build(actual, *, arena=None, register=False, **kwargs):
        nonlocal router
        if not register:return original(actual, arena=arena, register=register, **kwargs)
        assert actual is torch and arena is not None and router is None
        router = Router(torch, arena, rank)
        proxy = ModuleType('head_pair_model_torch')
        proxy.__dict__.update(vars(torch))
        library = ModuleType('head_pair_model_library')
        library.__dict__.update(vars(torch.library))
        library.custom_op = router.register
        proxy.library = library
        result = original(proxy, arena=router.arena, register=True, **kwargs)
        result.proof = dict(result.proof, head_pair='current_QKV_backward_shared_slot', source_heads=7, receiver_extra_heads=1)
        return result
    def destroy(group=None):
        if group is None:
            state['default_group_destroy_calls'] += 1
            try:
                if router is not None and not router.closed:
                    router.close()
                    state['closed_before_default_group_destroy'] = True
            finally:
                original_destroy(group)
        else:
            return original_destroy(group)
    provider.build = build
    torch.distributed.destroy_process_group = destroy
    try:
        yield state
    finally:
        body_failed = sys.exc_info()[0] is not None
        assert provider.build is build
        assert torch.distributed.destroy_process_group is destroy
        provider.build = original
        torch.distributed.destroy_process_group = original_destroy
        closed = False
        try:
            if router is not None and not router.closed:router.close()
            closed = True
        finally:
            state.update(router.receipt() if router is not None else {})
            state['provider_build_restored'] = provider.build is original
            state['destroy_process_group_restored'] = torch.distributed.destroy_process_group is original_destroy
            if router is not None and torch.cuda.is_initialized():
                stats = torch.cuda.memory_stats()
                external = router.arena.base.extension.stats()
                ipc = 0 if router.wire is None else router.wire.buffers.allocated_peak
                total = stats['reserved_bytes.all.peak']+external['peak_bytes']+ipc
                cap = (30 if rank in (0,1,5) else 23)*2**30
                state.update(combined_peak_upper_bytes=total, cap_bytes=cap,
                    OOMs=stats['num_ooms'], allocator_retries=stats['num_alloc_retries'])
                state['passed'] = (not body_failed and closed and router.forwards > 0 and total <= cap
                    and stats['num_ooms'] == stats['num_alloc_retries'] == 0)
            path = Path(output)
            path.mkdir(parents=True, exist_ok=True)
            (path/f'rank{rank}.head-pair.json').write_text(json.dumps(state, indent=2)+'\n')
        if router is not None and torch.cuda.is_initialized() and not state['passed']:
            raise RuntimeError('Peer attention model resource or lifecycle gate failed')
