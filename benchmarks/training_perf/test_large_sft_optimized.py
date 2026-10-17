import inspect

import pytest

from benchmarks.training_perf import large_sft_optimized as optimized


@pytest.mark.parametrize('fused_norm', [False, True])
def test_optimization_seams_bind_without_mutating_retained_sources(fused_norm):
    base = optimized.base
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    original = inspect.getsource(retained.native.run)
    _, seams = optimized.render_factory(inspect.getsource(base.make_rank_run), fused_norm)
    changed = original
    for before, after, count in seams:
        assert changed.count(before) == count
        changed = changed.replace(before, after, count)
    for before, after, count in reversed(seams):
        changed = changed.replace(after, before, count)
    assert changed == original
    assert inspect.getsource(retained.native.run) == original
    assert any(before == optimized.NORM_BEFORE for before, _, _ in seams) == fused_norm


def test_reuse_receipt_requires_consumed_outputs_and_complete_restoration(tmp_path):
    stats = dict(MLP_methods_restored=True,
                 reuse=dict(methods_restored=True, retained_cache_empty_after_close=True, sibling_hits=10))
    plan = dict(optimization='mlp_reuse')
    optimized.write_optimization(tmp_path, 2, plan, stats)
    assert (tmp_path / 'rank2.optimization.json').exists()
    stats['reuse']['sibling_hits'] = 0
    with pytest.raises(AssertionError):
        optimized.write_optimization(tmp_path, 2, plan, stats)
