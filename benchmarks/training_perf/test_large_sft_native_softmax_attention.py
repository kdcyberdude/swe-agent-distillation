import ast
import importlib.util

from benchmarks.training_perf import large_sft_native_softmax_attention as provider


def test_native_factory_source_inverse_changes_only_large_probability_and_pack_seams():
    spec = importlib.util.spec_from_file_location('native_softmax_test',provider.parent.NATIVE)
    native = importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    core,_,_ = native.sources()
    transformed = provider.transform(core);ast.parse(transformed)
    inverse = transformed
    for before,after in reversed(provider.SEAMS):inverse = inverse.replace(after,before,1)
    assert inverse == provider.parent.transform(core)


def test_dispatch_preserves_local_small_and_unaligned_final_query_fallbacks():
    assert not provider.admitted(1024,2047)
    assert not provider.admitted(None,12284)
    assert provider.admitted(None,12288)
    assert not provider.admitted(None,32101)
    assert provider.admitted(None,32212)
