import ast
import inspect

from benchmarks.training_perf import large_sft_native_backward_pack_attention as provider
from benchmarks.training_perf import large_sft_native_backward_pack_probe as probe


def test_only_probability_and_later_pack_seams_change():
    source = provider.source()
    ast.parse(source)
    for before,after in reversed(provider.SEAMS):source = source.replace(after,before,1)
    assert source == provider.parent.source()
    assert '12288 <= nkeys <= 32768 and nkeys % 4 == 0' in provider.source()


def test_full_current_gradients_checked_before_samples_discarded():
    source = probe.shared.render(inspect.getsource(probe.parent.main))
    assert source.index("if label == 'candidate':_gradient_bytes(") < source.index('            del gradients')
