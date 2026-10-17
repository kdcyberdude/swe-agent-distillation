import ast

from benchmarks.training_perf import large_sft_native_backward_kv_attention as provider
from benchmarks.training_perf import large_sft_native_backward_kv_run as worker


def test_composition_only_contains_the_independently_screened_seams():
    source = provider.source()
    ast.parse(source)
    assert source.replace(provider.kv.AFTER,provider.kv.BEFORE,1) == provider.packing.source()
    assert worker.factory.__globals__['delta'] is provider
    assert worker.rank_main.__globals__['make_run'] is worker.make_run
