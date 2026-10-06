"""Saved-artifact scope and discriminating outlier selection."""

from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import apv3_outlier_diagnostic_cpu as probe


def test_frozen_outliers_are_architecture_split_and_gate_stays_failed():
    result = probe.analyze()
    assert result["replay_status"] == "failed_numerical_gate"
    assert [row["action_index"] for row in result["selected"]] == [88, 103, 147, 156]
    row103, row147, row156 = result["selected"][1:]
    assert abs(row147["delta_5090"] - row147["delta_4090"]) < 0.00001
    assert abs(row103["cross_arch_learner_delta"]) > 0.14
    assert abs(row156["cross_arch_learner_delta"]) > 0.12
    assert result["proposed_probe"]["prefix_input_lengths"] == [1391, 1406, 1450, 1459]
    assert result["qualified_for_optimizer"] is False


def test_changed_saved_provenance_fails_closed(monkeypatch):
    monkeypatch.setattr(probe, "RESPONSE_SHA", "0" * 64)
    with pytest.raises(ValueError, match="frozen FIRST capture"):
        probe.analyze()
