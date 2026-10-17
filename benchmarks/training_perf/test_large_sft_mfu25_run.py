import inspect
from types import SimpleNamespace

import pytest

from benchmarks.training_perf import large_sft_mfu25_run as worker


@pytest.mark.parametrize('profile', [False, True])
def test_composed_worker_preserves_retained_runner_and_checkpoint_protocol(profile):
    retained = __import__('baseline32k-large-SFT600-observer-query600-worker-v1')
    original = inspect.getsource(retained.native.run)
    plan = dict(norm_native_reductions=False)
    function = worker.make_run(plan, SimpleNamespace(), object(), SimpleNamespace() if profile else None)
    assert function.sft600_source_inverse_verified
    private = inspect.getclosurevars(function).nonlocals['function']
    assert {'_qv_reuse', '_tail_checkpoint', '_write_extension'} <= set(private.__code__.co_names)
    assert ('_profile' in private.__code__.co_names) == profile
    assert inspect.getsource(retained.native.run) == original


def test_native_reduction_provider_is_bound_in_private_worker():
    function = worker.make_run(dict(norm_native_reductions=True), SimpleNamespace(), object())
    private = inspect.getclosurevars(function).nonlocals['function']
    assert private.__globals__['_optimized_norm_storage'] is worker.native_norms
    assert private.__globals__['_tail_checkpoint'] is worker.parent.saved.binding
