"""The retained-gradient auditor must catch zero-reference and peak outliers."""
import torch

from small_sft_late_storage_gradients import compare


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
