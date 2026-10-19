import pytest

from inference_31b_marlin_grid import grid_size


def test_physical_reference_is_unchanged_when_four_sms_are_reserved():
    assert grid_size(170,0)==170
    assert grid_size(170,4)==166


@pytest.mark.parametrize('sms,reserved',[(128,4),(170,1),(170,170)])
def test_unsupported_grid_rejected_before_calling_native_code(sms,reserved):
    with pytest.raises(ValueError):grid_size(sms,reserved)
