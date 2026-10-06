"""CPU attestation checks for checkpointed-forward CKPT1."""

from argparse import Namespace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_ckpt_probe_v2 as probe


def args():
    return Namespace(base=probe.BASE, output_dir=probe.OUTPUT, phase="forward",
                     max_seconds=900, forward_receipt=None)


def test_observed_state_is_fsynced_before_inherited_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setenv("LOCAL_RANK", "2")
    calls = []

    def configure(policy, *, disabled):
        calls.append(disabled)
        policy.text_model.is_gradient_checkpointing = True
        return True

    monkeypatch.setattr(probe.exception.base, "configure_gradient_checkpointing", configure)

    def inherited(_args):
        policy = SimpleNamespace(text_model=SimpleNamespace(is_gradient_checkpointing=False))
        enabled = probe.exception.base.configure_gradient_checkpointing(policy, disabled=True)
        receipt = json.loads((tmp_path / "checkpoint_state_rank_2.json").read_text())
        assert receipt == {"rank": 2, "is_gradient_checkpointing": True,
                           "use_reentrant": False, "allocator_caps_gib": probe.ORIGINAL_CAP_GIB}
        return {"phase": "forward", "optimizer_step": False, "gradient_checkpointing": enabled,
                "allocator_guard": {"gpu_kind": "4090", "allocator_cap_gib": 19.0}}

    monkeypatch.setattr(probe.exception, "run", inherited)
    result = probe.run(args())
    assert result["observed_is_gradient_checkpointing"] is True
    assert calls == [False]
    assert probe.exception.base.configure_gradient_checkpointing is configure


def test_fails_closed_when_property_is_not_enabled(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setenv("LOCAL_RANK", "3")
    monkeypatch.setattr(probe.exception.base, "configure_gradient_checkpointing",
                        lambda _policy, *, disabled: True)

    def inherited(_args):
        policy = SimpleNamespace(text_model=SimpleNamespace(is_gradient_checkpointing=False))
        probe.exception.base.configure_gradient_checkpointing(policy, disabled=True)

    monkeypatch.setattr(probe.exception, "run", inherited)
    with pytest.raises(RuntimeError, match="not observed"):
        probe.run(args())
    assert not (tmp_path / "checkpoint_state_rank_3.json").exists()


def test_rejects_changed_caps_and_backward(monkeypatch):
    fixture = args()
    fixture.phase = "backward"
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    monkeypatch.setattr(probe.exception.base, "CAP_GIB", {"5090": 23.0, "4090": 20.5})
    with pytest.raises(RuntimeError, match="Inherited allocator caps"):
        probe.run(args())


def test_manifest_pins_ckpt1_original_caps():
    manifest = json.loads((probe.OUTPUT / "manifest.json").read_text())
    assert manifest["id"] == "Q0A1025CKPT1"
    assert manifest["command"][8] == str(LAB / "adapters/qat_attention_1025_ckpt_probe_v2.py")
    assert manifest["resource_request"]["per_gpu_allocator_cap_gib_by_index"] == [21, 21, 19, 19, 19, 21]
    assert manifest["frozen_forward_contract"]["gradient_checkpointing"] is True
