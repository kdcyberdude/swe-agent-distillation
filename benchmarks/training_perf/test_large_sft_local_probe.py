"""CPU checks for diagnostic gates and meaningful singleton support."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import large_sft_local_probe as probe


def test_nearest_bf16_floor_is_reported_without_coordinate_gate():
    torch = pytest.importorskip("torch")
    reference = torch.ones(10000, dtype=torch.float64) * 1.001
    actual = reference.to(torch.bfloat16)
    actual[0] = 1.125
    result = probe.metrics(torch, actual, reference, "Y")
    assert result["norm_finite_screen_pass"]
    assert result["nearest_BF16_reference_relative_L2"] > 0
    assert result["significant_outliers_raw"] == 1
    assert result["significant_outliers_excess_over_floor"] <= result["significant_outliers_raw"]


def test_norm_and_finite_remain_required():
    torch = pytest.importorskip("torch")
    assert not probe.metrics(torch, torch.ones(4) * 2, torch.ones(4), "gQ")["norm_finite_screen_pass"]
    assert not probe.metrics(torch, torch.full((4,), float("nan")), torch.ones(4), "Y")["norm_finite_screen_pass"]


def test_singleton_uses_first_nonzero_row():
    torch = pytest.importorskip("torch")
    incoming = torch.zeros(1, 9, 4, 3)
    incoming[:, 5, 2, 1] = 7
    index, selected = probe.singleton_incoming(torch, incoming)
    assert index == 5
    assert selected.count_nonzero() == 1
    assert selected.shape == (1, 1, 4, 3)
    with pytest.raises(ValueError, match="nonzero"):
        probe.singleton_incoming(torch, torch.zeros_like(incoming))
