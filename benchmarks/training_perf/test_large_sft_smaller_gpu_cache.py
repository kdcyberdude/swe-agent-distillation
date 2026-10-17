from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_smaller_gpu_cache_run as candidate


def test_scope_changes_only_placement_and_bounded_host_capacity_then_restores():
    source = candidate.upstream.pipeline.original
    originals = source.GPU_LAYERS,source.CPU_LIMIT,source.Cache.finish
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.placement():
            assert source.GPU_LAYERS == tuple(range(54,60))
            assert source.CPU_LIMIT == candidate.CPU_LIMIT == 16642998272
            assert candidate.upstream.cache.GPU_LAYERS is source.GPU_LAYERS
            assert source.GPU_LIMIT == 4*2**30
            raise RuntimeError('retained failure')
    assert (source.GPU_LAYERS,source.CPU_LIMIT,source.Cache.finish) == originals


@pytest.mark.parametrize('CPU_layers,GPU_layers,passed',[(54,6,True),(53,7,False)])
def test_finish_checks_every_layer_release_and_new_exact_cardinality(CPU_layers,GPU_layers,passed):
    source = candidate.upstream.pipeline.original
    state = object.__new__(source.Cache)
    state.stats = dict(stored_layers=list(range(60)),restored_layers=list(reversed(range(60))),
        CPU_layers=CPU_layers,GPU_layers=GPU_layers,core_forward_skips=60)
    state.objective = 1
    state.entries,state.gpu_bytes,state.active_O = {},0,None
    released = []
    state.pool = SimpleNamespace(release=lambda:released.append(True),report=lambda:dict(released=True))
    with candidate.placement():
        if passed:state.finish()
        else:
            with pytest.raises(AssertionError):state.finish()
    assert bool(released) == passed
    if passed:assert state.stats['closed'] and not state.stats['failed']
