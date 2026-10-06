"""CPU-only exact-source and control-flow checks for prospective update."""

from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import qat_attention_1025_ckpt_update_probe_v1 as probe


def args():
    return Namespace(base=probe.backward.MODEL, forward_receipt=probe.backward.FORWARD,
                     output_dir=probe.OUTPUT, phase="backward", max_seconds=900)


def test_exact_backward_receipts_are_required(monkeypatch):
    probe.validate_args(args())
    monkeypatch.setattr(probe, "BACKWARD_SHA256", ("0" * 64,) + probe.BACKWARD_SHA256[1:])
    with pytest.raises(ValueError, match="receipt changed"):
        probe.validate_args(args())


def test_changed_phase_root_or_existing_output_rejected(tmp_path, monkeypatch):
    fixture = args()
    fixture.phase = "forward"
    with pytest.raises(ValueError, match="exact"):
        probe.validate_args(fixture)
    fixture = args()
    fixture.output_dir = tmp_path
    with pytest.raises(ValueError, match="exact"):
        probe.validate_args(fixture)
    monkeypatch.setattr(probe, "CHECKPOINT", tmp_path)
    with pytest.raises(FileExistsError, match="already exists"):
        probe.validate_args(args())


def test_update_hook_runs_inside_inherited_backward_and_restores_sources(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setattr(probe, "validate_args", lambda _: None)
    old_output = probe.backward.OUTPUT
    old_audit = probe.base.gradient_audit
    payload = {"optimizer_step_count": 1, "adapter_export_reload": True}

    def fake_update(policy, audit, rank):
        assert rank == 0
        assert audit is old_audit
        return {"q_lora_B_grad_norm": 1.0}, payload

    def fake_backward(_args):
        assert probe.backward.OUTPUT == tmp_path
        assert probe.base.gradient_audit is not old_audit
        gradients = probe.base.gradient_audit(object())
        return {"rank": 0, "phase": "backward", "status": "pass",
                "optimizer_step": False, "gradients": gradients}

    monkeypatch.setattr(probe, "update_after_audit", fake_update)
    monkeypatch.setattr(probe.backward, "run", fake_backward)
    result = probe.run(args())
    assert result["optimizer_step"] is True
    assert result["real_rollouts"] == 0
    assert result["optimizer_step_count"] == 1
    assert probe.backward.OUTPUT == old_output
    assert probe.base.gradient_audit is old_audit


def test_update_exception_is_durable_before_inherited_teardown(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(probe, "OUTPUT", tmp_path)
    monkeypatch.setattr(probe, "validate_args", lambda _: None)

    def failed_update(*_):
        raise RuntimeError("synthetic optimizer failure")

    def fake_backward(_args):
        try:
            probe.base.gradient_audit(object())
        finally:
            row = json.loads((tmp_path / "update_exception_rank_0.json").read_text())
            assert row["phase"] == "optimizer_export_resume"
            assert row["ckptback0_receipt_sha256"] == probe.BACKWARD_SHA256[0]

    monkeypatch.setattr(probe, "update_after_audit", failed_update)
    monkeypatch.setattr(probe.backward, "run", fake_backward)
    with pytest.raises(RuntimeError, match="synthetic optimizer failure"):
        probe.run(args())


def test_exact_mask_hook_allows_three_identical_forwards_only():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[2, 3, 4]])
    mask = torch.ones_like(ids)
    seen = []
    hook = probe.repeatable_exact_mask(ids, mask, seen)
    for _ in range(3):
        _, kwargs = hook(None, (), {"input_ids": ids, "use_cache": False})
        assert torch.equal(kwargs["attention_mask"], mask)
    assert seen == [True]
    with pytest.raises(RuntimeError, match="Unexpected"):
        hook(None, (), {"input_ids": ids, "use_cache": False})
    changed = probe.repeatable_exact_mask(ids, mask, [])
    with pytest.raises(RuntimeError, match="Unexpected"):
        changed(None, (), {"input_ids": torch.tensor([[2, 3, 5]]), "use_cache": False})


def test_manifest_keeps_original_caps_and_synthetic_scope():
    manifest = json.loads((probe.OUTPUT / "manifest.json").read_text())
    assert manifest["id"] == "Q0A1025CKPTUPDATE0"
    assert manifest["resource_request"]["per_gpu_allocator_cap_gib_by_index"] == [21, 21, 19, 19, 19, 21]
    assert manifest["frozen_update_contract"]["real_rollouts"] == 0
    assert manifest["frozen_update_contract"]["optimizer_steps"] == 1
