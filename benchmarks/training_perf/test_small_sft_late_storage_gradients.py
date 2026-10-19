"""The retained-gradient auditor must catch zero-reference and peak outliers."""
import torch
import pytest

from small_sft_late_storage_gradients import compare, initialization


def test_zero_and_identical_reference():
    zero = torch.zeros(10, dtype=torch.bfloat16)
    assert compare(torch, zero, zero)['passed']
    changed = zero.clone()
    changed[2] = 1
    assert not compare(torch, zero, changed)['passed']


def test_l2_and_significant_outlier_are_independent():
    reference = torch.ones(1000, dtype=torch.bfloat16)
    changed = reference.clone()
    changed[0] = 1.25
    row = compare(torch, reference, changed)
    assert row['relative_L2'] < .02 and row['max_error_over_reference_peak'] > .20
    assert not row['passed'] and row['significant_relative_error_above_20percent'] == 1


def test_initialization_uses_full_aggregate_rank_records_and_requires_agreement():
    names = [f'parameter_{i}' for i in range(100)]
    result = dict(per_rank=[dict(rank=rank, initial_adapter_sha256='same', parameter_names=names)
                            for rank in range(6)])
    assert initialization(result) == dict(initial_adapter_sha256='same', parameter_names=names)
    result['per_rank'][5]['initial_adapter_sha256'] = 'changed'
    with pytest.raises(AssertionError):
        initialization(result)
