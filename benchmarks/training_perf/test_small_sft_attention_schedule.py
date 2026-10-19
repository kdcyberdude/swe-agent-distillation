"""New query schedules reuse bounded scratch without stale heads or ragged rows."""
from types import FunctionType

import pytest
import torch

from benchmarks.training_perf import small_sft_attention_schedule as schedule
from benchmarks.training_perf.test_small_sft_schedule_binding import FakeTorch
from benchmarks.training_perf.test_small_sft_util50_workspace import Kernel


@pytest.mark.parametrize('cap', [(8, 9), (12, 0)])
@pytest.mark.parametrize('tile', [0, 1, 2, 3])
def test_scratch_schedule_and_ragged_head_outputs(cap, tile):
    torch.manual_seed(29)
    q, k, v, g, o = [torch.randn(1, 17, 8, 5, dtype=torch.bfloat16) / 4 for _ in range(5)]
    lse = torch.randn(1, 8, 17)
    outputs = []
    for selection in (0, tile):
        fake = FakeTorch(cap)
        schedule.create(fake, enabled=True, tile=selection)
        original = fake.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
        chunk, slow, fast = schedule.CONFIGS[selection]
        heads = slow if cap[0] == 8 else fast
        assert chunk in original.__code__.co_consts
        code = original.__code__.replace(co_consts=tuple(4 if type(c) is int and c == chunk else c
                                                       for c in original.__code__.co_consts))
        fn = FunctionType(code, dict(original.__globals__), closure=original.__closure__)
        cells = dict(zip(fn.__code__.co_freevars, [c.cell_contents for c in fn.__closure__]))
        assert cells['group_heads'] == heads

        def delta(out, incoming, dst, *args, **kwargs):
            dst.copy_((out.float() * incoming.float()).sum(-1).squeeze(0).T)

        def pack(q, k, v, g, lse, d, p, ds, length, rows, end, start, *args, **kwargs):
            qs, ks, vs, gs = [t.transpose(1, 2).squeeze(0).float() for t in (q[:, start:end], k[:, :end], v[:, :end], g[:, start:end])]
            prob = (qs @ ks.transpose(-1, -2) - lse.squeeze(0)[:, start:end, None]).exp()
            prob *= torch.arange(end)[None, :] <= torch.arange(start, end)[:, None]
            p.copy_(prob)
            ds.copy_(prob * (gs @ vs.transpose(-1, -2) - d[:, start:end, None]))

        cells['parent'].kernels = lambda: (Kernel(delta),)
        fn.__globals__['kernel'] = lambda: Kernel(pack)
        fn.__globals__['_accumulate'] = lambda t, out, left, right: out.add_(left.float().transpose(-1, -2) @ right.float())

        class Allocations:
            def __init__(self):
                self.shapes = []

            def __getattr__(self, name):
                return getattr(torch, name)

            def empty(self, shape, **kwargs):
                self.shapes.append(tuple(shape))
                return torch.empty(shape, **kwargs)

        recorded = Allocations()
        outputs.append(fn(recorded, g, q, k, v, o, lse))
        assert recorded.shapes == [(2, heads, 4, 17), *[(heads, 17)] * (8 // heads)]
    for expected, actual in zip(*outputs):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_explicit_admission_required():
    with pytest.raises(ValueError, match='Explicit'):
        schedule.create(None)
