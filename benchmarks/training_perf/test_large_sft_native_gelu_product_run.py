import ast

import pytest

from benchmarks.training_perf import large_sft_native_gelu_product_run as candidate


def test_forward_inverse_preserves_original_physical_gemms_and_warm_checks():
    source = candidate.forward_source()
    ast.parse(source)
    assert 'intermediate = _native_product(gate_value,up_value)' in source
    assert 'Warm paired MLP forward bytes differ' in source
    assert 'pieces.append(original(inputs[:,start:start+1024]))' in source
    assert 'module.gate_proj(part),module.up_proj(part)' in source


def test_paired_binding_restored_after_failed_scope():
    original = candidate.paired.binding
    with pytest.raises(RuntimeError,match='retained failure'):
        with candidate.scoped({}):
            assert candidate.paired.binding is not original
            raise RuntimeError('retained failure')
    assert candidate.paired.binding is original
