import pytest

from inference_31b_fixed_window import fixed_window_seconds


@pytest.mark.parametrize('seconds', [120, 600])
def test_binary_exponent_boundary_keeps_the_exact_declared_nanosecond_window(seconds):
    begin = 65490.000000001
    end = begin+seconds
    assert end-begin != seconds
    assert fixed_window_seconds(begin, end, seconds) == seconds


@pytest.mark.parametrize('difference', [-1e-9, 1e-9])
def test_one_nanosecond_short_or_long_is_rejected(difference):
    begin = 65490.000000001
    with pytest.raises(ValueError): fixed_window_seconds(begin, begin+120+difference, 120)
