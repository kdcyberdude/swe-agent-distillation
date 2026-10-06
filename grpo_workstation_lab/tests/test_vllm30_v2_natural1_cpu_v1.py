"""CPU-only NATURAL1 socket-path retry and source-identity tests."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import secrets
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import vllm30_v2_natural1_tmp_v1 as temp
import vllm30_v2_natural1_resident_launcher_v1 as launcher
import vllm30_v2_natural1_live_witness_v1 as witness
import vllm30_v2_natural1_actor_admission_v1 as admission


def test_short_zmq_path_and_pinned_launcher_dry_plan():
    data = launcher.plan()
    assert data["experiment_id"] == "VLLM30V2NATURAL1"
    assert data["service_unit_required"] == temp.UNIT
    assert data["environment"]["TMPDIR"] == str(temp.TMP)
    assert data["environment"]["VLLM_RPC_BASE_PATH"] == str(temp.TMP)
    assert data["max_zmq_socket_path_bytes"] <= 107
    assert data["environment"]["GRPO_LAB_V2_RESIDENT_DIR"].endswith(
        "VLLM30V2NATURAL1/resident")
    assert data["context_total_configured_tokens"] == 65536
    assert data["adapter_state"] == "none_loaded; rank_32_serving_cap_only"
    assert not temp.TMP.exists()


def test_private_temp_create_and_owned_cleanup(monkeypatch):
    path = Path(f"/tmp/grpo-v2n1-test-{os.getuid()}-{secrets.token_hex(4)}")
    monkeypatch.setattr(temp, "TMP", path)
    try:
        temp.create_tmp("a" * 32, path)
        assert path.stat().st_mode & 0o777 == 0o700
        marker = json.loads((path / temp.MARKER).read_text())
        assert marker["inode"] == path.stat().st_ino
        assert (path / temp.MARKER).stat().st_mode & 0o777 == 0o600
        with pytest.raises(ValueError, match="active"):
            temp.cleanup_tmp(path, active=True)
        temp.cleanup_tmp(path, active=False)
        assert not path.exists()
    finally:
        if path.exists() and path.is_dir():
            temp.cleanup_tmp(path, active=False)


def test_temp_rejects_existing_symlink_and_long_path(tmp_path):
    path = Path(f"/tmp/grpo-v2n1-test-{os.getuid()}-{secrets.token_hex(4)}")
    path.symlink_to(tmp_path)
    try:
        with pytest.raises(FileExistsError):
            temp.check_tmp_path(path)
        with pytest.raises(ValueError, match="cleanup path"):
            temp.cleanup_tmp(path, active=False)
    finally:
        path.unlink()
    with pytest.raises(ValueError, match="exceeds safe bound"):
        temp.check_tmp_path(Path("/tmp/" + "x" * 90))


def test_cleanup_refuses_deactivating_unit(monkeypatch):
    monkeypatch.setattr(temp.subprocess, "run", lambda *args, **kwargs:
        SimpleNamespace(stdout="ActiveState=deactivating\nMainPID=123\nControlGroup=/x\n"))
    assert temp.unit_active() is True
    monkeypatch.setattr(temp.subprocess, "run", lambda *args, **kwargs:
        SimpleNamespace(stdout="ActiveState=inactive\nMainPID=0\nControlGroup=\n"))
    assert temp.unit_active() is False


def test_fresh_actor_plan_and_model_preflight_are_pinned():
    assert witness.UNIT == temp.UNIT
    assert witness.ARTIFACT == launcher.ARTIFACT
    assert witness._local_pins()["preflight"]["sha256"] == launcher.WEIGHT_SHA256_RECORDED
    actor_path = launcher.ARTIFACT / "actor_control_plan.json"
    digest = hashlib.sha256(actor_path.read_bytes()).hexdigest()
    plan = json.loads(actor_path.read_text())
    assert plan["id"] == "VLLM30V2NATURAL1"
    assert digest == witness.ACTOR_PLAN_SHA == admission.ACTOR_PLAN_SHA
