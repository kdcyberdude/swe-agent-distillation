import pytest
import torch

from benchmarks.training_perf.inference_adk_qat_numeric import error_metrics, unpack_w4a16


def test_original_packing_handles_signed_storage_and_group_boundaries():
    packed = torch.tensor([[0x76543210, -19088744] * 4] * 2, dtype=torch.int32)
    scales = torch.tensor([[1., .5], [.25, 2.]], dtype=torch.bfloat16)
    values = torch.tensor(list(range(-8, 8)) * 4, dtype=torch.float64)
    expected = torch.stack([torch.cat((values[:32], values[32:] / 2)),
                            torch.cat((values[:32] / 4, values[32:] * 2))])
    result = unpack_w4a16(packed, scales)
    assert result.dtype == torch.float64 and torch.equal(result, expected)


def test_reference_keeps_scale_products_exact_instead_of_rounding_to_BF16():
    packed = torch.full((1, 4), -1, dtype=torch.int32)  # Every nibble15 represents +7.
    scales = torch.tensor([[.10009765625]], dtype=torch.bfloat16)
    result = unpack_w4a16(packed, scales)
    assert torch.equal(result, torch.full((1, 32), 7 * .10009765625, dtype=torch.float64))
    assert not torch.equal(result, result.to(torch.bfloat16).to(torch.float64))


def test_reference_rejects_changed_scale_precision():
    with pytest.raises(ValueError, match='BF16 group32'):
        unpack_w4a16(torch.zeros((1, 4), dtype=torch.int32), torch.ones((1, 1)))


def test_error_metrics_use_one_reference_scale_and_report_outliers():
    reference = torch.ones((2, 2), dtype=torch.float64)
    actual = reference.clone()
    actual[0, 1] = 1.125
    result = error_metrics(reference, actual)
    assert result['normalized_RMS_error'] == .0625
    assert result['max_absolute_error_over_reference_RMS'] == .125
    assert result['absolute_error_percentiles']['100'] == .125
    assert error_metrics(reference, reference)['normalized_RMS_error'] == 0


def test_error_metrics_reject_nonfinite_outputs():
    with pytest.raises(ValueError, match='Nonfinite'):
        error_metrics(torch.ones(1, dtype=torch.float64), torch.tensor([float('nan')]))


def test_reported_percentiles_match_standard_linear_quantiles():
    reference = torch.zeros(11, dtype=torch.float64)
    actual = torch.tensor([9, 0, 1, 2, 3, 8, 5, 6, 7, 4, 10], dtype=torch.float64)
    result = error_metrics(reference, actual)['absolute_error_percentiles']
    for p in (50, 90, 99, 99.9, 100):
        assert result[str(p)] == pytest.approx(torch.quantile(actual, p / 100).item())
