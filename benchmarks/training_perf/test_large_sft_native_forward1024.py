import ast
import pytest
from benchmarks.training_perf import large_sft_native_forward1024 as candidate
from benchmarks.training_perf import large_sft_run as base


def test_native_forward_geometry_transform_has_exact_inverse_and_same_precision():
    provider=base.load(base.RESEARCH/'baseline32k-large-natural-attention-v1.py','native_forward1024_test')
    original=provider.sources()[0]
    expected=candidate.native.transform(original)
    changed=candidate.transform(original);ast.parse(changed)
    assert changed.replace(candidate.AFTER,candidate.BEFORE,1)==expected
    assert 'torch.float16' not in changed and 'out_dtype=torch.float32' in changed
    with pytest.raises(AssertionError):candidate.transform(original.replace(candidate.BEFORE,''))


def test_native_forward1024_is_default_off():
    with pytest.raises(ValueError):candidate.create(None)
