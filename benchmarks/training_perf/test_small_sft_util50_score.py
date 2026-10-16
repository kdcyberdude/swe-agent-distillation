"""Tile selection preserves BF16/F32 packing and the qualified query/head schedule."""
import importlib.util
from pathlib import Path
import pytest
from benchmarks.training_perf.test_small_sft_schedule_binding import FakeTorch

H = Path(__file__).with_name('research')


@pytest.mark.parametrize('cap', [(8, 9), (12, 0)])
@pytest.mark.parametrize('tile', range(6))
def test_packing_dtype_and_vjp_schedule_are_unchanged(cap, tile):
    p = H / 'small_sft_util50_score_tiles.py'
    spec = importlib.util.spec_from_file_location('tile_test', p)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    torch = FakeTorch(cap);module.create(torch, enabled=True, tile=tile)
    vjp = torch.ops_registered['small_sft::global_bmm_backward'].__globals__['_vjp']
    cells = dict(zip(vjp.__code__.co_freevars, [c.cell_contents for c in vjp.__closure__]))
    assert cells['group_heads'] == (2 if cap[0] == 8 else 1)
    assert 2048 in vjp.__code__.co_consts
    packing = vjp.__globals__['kernel']
    source = packing.__wrapped__.__globals__['SOURCE']
    assert 'tl.dot(q,k,score)' in source and 'tl.dot(g,v,dp)' in source
    assert 'tl.float16' not in source and 'p.to(tl.bfloat16)' in source
