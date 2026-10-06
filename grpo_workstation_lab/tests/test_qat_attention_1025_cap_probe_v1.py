"""CPU checks for the one-factor allocator-cap change."""

from argparse import Namespace
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_cap_probe_v1 as probe


def args():
    return Namespace(base=probe.BASE, output_dir=probe.OUTPUT, phase="forward",
                     max_seconds=900, forward_receipt=None)


def test_exact_forward_contract_and_cap_vector(monkeypatch):
    assert probe.CAP_GIB == {"5090": 23.0, "4090": 20.5}
    assert probe.exception.base.CAP_GIB == {"5090": 21.0, "4090": 19.0}
    seen = []

    def inherited(passed):
        assert passed is fixture
        seen.append(probe.exception.base.CAP_GIB.copy())
        return {"phase": "forward", "optimizer_step": False,
                "allocator_guard": {"gpu_kind": "4090", "allocator_cap_gib": 20.5}}

    fixture = args()
    monkeypatch.setattr(probe.exception, "run", inherited)
    assert probe.run(fixture)["allocator_guard"]["allocator_cap_gib"] == 20.5
    assert seen == [probe.CAP_GIB]
    assert probe.exception.base.CAP_GIB == {"5090": 21.0, "4090": 19.0}


def test_cap_restored_after_forward_exception(monkeypatch):
    def inherited(_):
        assert probe.exception.base.CAP_GIB == probe.CAP_GIB
        raise RuntimeError("saved forward failure")

    monkeypatch.setattr(probe.exception, "run", inherited)
    with pytest.raises(RuntimeError, match="saved forward failure"):
        probe.run(args())
    assert probe.exception.base.CAP_GIB == {"5090": 21.0, "4090": 19.0}


def test_rejects_backward_other_output_and_changed_inherited_caps(monkeypatch, tmp_path):
    fixture = args()
    fixture.phase = "backward"
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    fixture = args()
    fixture.output_dir = tmp_path
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    fixture = args()
    monkeypatch.setattr(probe.exception.base, "CAP_GIB", {"5090": 23.0, "4090": 21.0})
    with pytest.raises(RuntimeError, match="Inherited allocator caps changed"):
        probe.run(fixture)


def test_guard_must_report_new_cap(monkeypatch):
    monkeypatch.setattr(probe.exception, "run", lambda _: {
        "phase": "forward", "optimizer_step": False,
        "allocator_guard": {"gpu_kind": "4090", "allocator_cap_gib": 21.0}})
    with pytest.raises(RuntimeError, match="Observed allocator cap"):
        probe.run(args())
