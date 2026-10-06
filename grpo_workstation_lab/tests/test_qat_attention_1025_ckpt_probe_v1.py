"""CPU checks for the one-factor nonreentrant checkpointing change."""

from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_ckpt_probe_v1 as probe


def args():
    return Namespace(base=probe.BASE, output_dir=probe.OUTPUT, phase="forward",
                     max_seconds=900, forward_receipt=None)


def test_checkpointing_enabled_under_original_caps_and_restored(monkeypatch):
    original = probe.exception.base.configure_gradient_checkpointing
    calls = []

    def configure(policy, *, disabled):
        calls.append(disabled)
        return not disabled

    monkeypatch.setattr(probe.exception.base, "configure_gradient_checkpointing", configure)

    def inherited(_args):
        assert probe.exception.base.CAP_GIB == {"5090": 21.0, "4090": 19.0}
        enabled = probe.exception.base.configure_gradient_checkpointing(object(), disabled=True)
        return {"phase": "forward", "optimizer_step": False,
                "gradient_checkpointing": enabled,
                "allocator_guard": {"gpu_kind": "4090", "allocator_cap_gib": 19.0}}

    monkeypatch.setattr(probe.exception, "run", inherited)
    assert probe.run(args())["gradient_checkpointing"] is True
    assert calls == [False]
    assert probe.exception.base.configure_gradient_checkpointing is configure
    assert original is not configure


def test_restores_hook_after_forward_exception(monkeypatch):
    original = probe.exception.base.configure_gradient_checkpointing
    monkeypatch.setattr(probe.exception, "run", lambda _: (_ for _ in ()).throw(RuntimeError("forward failed")))
    with pytest.raises(RuntimeError, match="forward failed"):
        probe.run(args())
    assert probe.exception.base.configure_gradient_checkpointing is original


def test_rejects_other_phase_output_cap_or_unattested_checkpointing(monkeypatch, tmp_path):
    fixture = args()
    fixture.phase = "backward"
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    fixture = args()
    fixture.output_dir = tmp_path
    with pytest.raises(ValueError, match="exact"):
        probe.run(fixture)
    monkeypatch.setattr(probe.exception.base, "CAP_GIB", {"5090": 23.0, "4090": 20.5})
    with pytest.raises(RuntimeError, match="Inherited allocator caps"):
        probe.run(args())
    monkeypatch.setattr(probe.exception.base, "CAP_GIB", probe.ORIGINAL_CAP_GIB.copy())
    monkeypatch.setattr(probe.exception, "run", lambda _: {
        "phase": "forward", "optimizer_step": False, "gradient_checkpointing": False})
    with pytest.raises(RuntimeError, match="checkpointed forward"):
        probe.run(args())


def test_manifest_keeps_original_caps_and_forward_only():
    manifest = json.loads((probe.OUTPUT / "manifest.json").read_text())
    request = manifest["resource_request"]
    assert manifest["command"][8] == str(LAB / "adapters/qat_attention_1025_ckpt_probe_v1.py")
    assert manifest["frozen_forward_contract"]["gradient_checkpointing"] is True
    assert manifest["frozen_forward_contract"]["optimizer_step"] is False
    assert request["per_gpu_allocator_cap_gib_by_index"] == [21, 21, 19, 19, 19, 21]
    assert request["timeout_seconds"] == 900
    assert manifest["external_controls_required"]["no_rank_local_progress_stop_seconds"] == 120
