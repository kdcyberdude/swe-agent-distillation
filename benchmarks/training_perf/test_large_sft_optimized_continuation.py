import inspect

import pytest

from benchmarks.training_perf import large_sft_optimized_continuation as continuation


@pytest.mark.parametrize('optimization', ['control', 'mlp_reuse', 'mlp_reuse_norm_vjp'])
def test_continuation_preserves_restore_update_and_common_native_quality(optimization):
    parent = continuation.original
    native = parent.base.load(parent.base.RESEARCH / 'baseline32k-large-sft-sustained-worker-v1.py', 'CPU_continuation')
    source = parent.render_run(inspect.getsource(native.run))
    candidate = continuation.render_run(source, optimization)
    assert '_continuation.restore(locals())' in candidate
    assert '_continuation.completed(locals())' in candidate
    assert '_evaluate_quality(locals())' in candidate
    assert "stage('real_Adam_update',optimizer.step)" in candidate
    assert "optimizer_steps=4" in candidate
    if optimization == 'control':
        assert candidate == source
    else:
        assert '_projection_reuse(policy, native, enabled=True)' in candidate
        assert ('norm_storage = _optimized_norm_storage' in candidate) == (optimization == 'mlp_reuse_norm_vjp')


def test_qkv_tail_continuation_keeps_genuine_update_restore_and_evaluation():
    parent = continuation.original
    native = parent.base.load(parent.base.RESEARCH / 'baseline32k-large-sft-sustained-worker-v1.py', 'CPU_qkv_continuation')
    original = parent.render_run(inspect.getsource(native.run))
    source = continuation.render_qkv_tail(continuation.render_run(original, 'mlp_reuse_norm_vjp'))
    assert '_qv_reuse(policy, native, enabled=True)' in source
    assert '_tail_checkpoint(policy, runtime.weights, enabled=True)' in source
    assert '_saved_tail_forward' in source
    assert "optimizer_steps=4" in source and '_evaluate_quality(locals())' in source
