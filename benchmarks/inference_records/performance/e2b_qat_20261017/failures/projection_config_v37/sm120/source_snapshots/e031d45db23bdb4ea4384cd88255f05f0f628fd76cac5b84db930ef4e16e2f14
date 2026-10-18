import pytest
import torch

from inference_adk_qat_bf16_budget import metrics


def test_correct_rounding_can_exceed_raw_max_RMS_bound_without_computation_error():
    exact = torch.zeros(65536, dtype=torch.float64)
    exact[0] = 257.  # Halfway between BF16 values256 and258; nearest-even is256.
    value = exact.to(torch.bfloat16)
    assert value[0] == 256
    result = metrics(exact, value)
    assert result['original_raw_max_bound_impossible_for_BF16']
    assert result['max_absolute_error_over_reference_RMS'] > .0625
    assert result['normalized_RMS_error'] < .0078125
    assert result['max_excess_over_reference_RMS'] == 0 and result['passed']


def test_computation_outlier_is_rejected_even_when_aggregate_RMS_is_small():
    exact = torch.ones(65536, dtype=torch.float64)
    value = exact.to(torch.bfloat16)
    value[0] = 1.125
    result = metrics(exact, value)
    assert result['normalized_RMS_error'] < .0078125
    assert result['nearest_BF16_floor']['max_absolute_error_over_reference_RMS'] == 0
    assert result['max_excess_over_reference_RMS'] == .125 and not result['passed']


def test_budget_cannot_silently_change_original_output_precision():
    with pytest.raises(ValueError, match='original BF16'):
        metrics(torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.float32))
