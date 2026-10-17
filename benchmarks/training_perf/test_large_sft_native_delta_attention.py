import ast
import inspect

from benchmarks.training_perf import large_sft_native_delta_attention as provider
from benchmarks.training_perf import large_sft_native_delta_forward_probe as probe


def test_only_large_global_delta_expression_changes_from_original_compute():
    whole = provider.packed.source()
    node = next(n for n in ast.parse(whole).body if isinstance(n,ast.FunctionDef) and n.name == '_compute')
    assert provider.source().replace(provider.AFTER,provider.BEFORE,1) == ast.get_source_segment(whole,node)


def test_current_gradient_bytes_checked_before_discarding_full_output_tensors():
    source = probe.render(inspect.getsource(probe.parent.main));ast.parse(source)
    assert source.index("if label == 'candidate':_gradient_bytes(") < source.index('            del gradients')
