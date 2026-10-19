"""Coordinate metrics distinguish cancellation and tiny-reference sign changes."""
import math
import pytest
import torch
from benchmarks.training_perf import large_sft_same_state_readout as readout


def test_coordinate_errors_and_tiny_sign_changes():
    a = torch.tensor([1.,-2.,0.,1e-5])
    b = torch.tensor([1.,-1.,0.,-1e-5])
    row = readout.coordinates(a,b)
    assert row['relative_L2'] == pytest.approx(math.sqrt((1+4e-10)/(5+1e-10)))
    assert row['changed_coordinates'] == 2
    assert row['opposite_signs'] == row['opposite_signs_with_native_below_0_001_RMS'] == 1
    assert row['significant_difference_count'] == 1
    combined = readout.aggregate([row,row])
    assert combined['relative_L2'] == row['relative_L2'] and combined['numel'] == 8
    assert combined['parameters_above_relative_L2']['0.05'] == 2


def test_zero_reference_does_not_hide_new_gradient():
    z = torch.zeros(2)
    assert readout.coordinates(z,z)['relative_L2'] == 0
    row = readout.coordinates(z,torch.ones(2))
    assert row['relative_L2'] is None and row['significant_difference_count'] == 2
    assert readout.aggregate([row])['parameters_above_relative_L2']['0.05'] == 1


def test_incompatible_or_nonfinite_gradients_fail_closed():
    with pytest.raises(AssertionError):
        readout.coordinates(torch.zeros(2),torch.zeros(3))
    with pytest.raises(AssertionError):
        readout.coordinates(torch.tensor([float('nan')]),torch.ones(1))
