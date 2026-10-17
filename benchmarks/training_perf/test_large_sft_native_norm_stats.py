import inspect

from benchmarks.training_perf import large_sft_native_norm_stats as candidate


def test_only_native_statistics_are_replaced():
    original = inspect.getsource(candidate.parent.vjp)
    assert original.count(candidate.OLD) == 1
    assert original.replace(candidate.OLD,candidate.NEW).replace(candidate.NEW,candidate.OLD) == original
    marker = object()
    function = candidate.create_vjp(marker)
    assert function.__globals__['_statistics'] is marker
    assert function.__globals__['kernel'] is candidate.parent.kernel
    assert 'pow' in function.__code__.co_names


def test_native_reduction_and_rounding_boundaries_are_explicit():
    assert 'column=lane*4;column<dim;column+=128' in candidate.SOURCE
    assert 'square[j]+__fmul_rn(a,a)' in candidate.SOURCE
    assert '__float2bfloat16_rn' in candidate.SOURCE
    assert 'config.step_input==32' in candidate.SOURCE
    assert 'config.output_mult[1]==1' in candidate.SOURCE
    assert 'rows>=16' in candidate.SOURCE
