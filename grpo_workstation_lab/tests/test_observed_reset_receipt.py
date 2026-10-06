"""Mocked CPU tests: no Docker, server, GPU, or verifier invocation."""

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest


PATH = Path(__file__).resolve().parents[1] / "adapters/observed_reset_receipt.py"
SPEC = importlib.util.spec_from_file_location("observed_reset_receipt", PATH)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

CONTAINER_ID = "a" * 64
IMAGE_ID = "sha256:" + "b" * 64


class FakeEnvironment:
    created = []

    def __init__(self, **kwargs):
        self.config = kwargs
        self.container_id = CONTAINER_ID
        self.created.append(self)


def fake_run(argv, **kwargs):
    if argv[:3] == ["docker", "image", "inspect"]:
        return SimpleNamespace(returncode=0, stdout=IMAGE_ID + "\n")
    if argv[:2] == ["docker", "inspect"]:
        return SimpleNamespace(returncode=0, stdout=json.dumps([{
            "Id": CONTAINER_ID, "Image": IMAGE_ID, "Name": "/minisweagent-fixture",
            "Created": "2026-09-28T00:00:00Z",
            "State": {"Running": True}, "Config": {"Image": MOD.RUNNER.IMAGE}}]))
    if argv[:3] == ["docker", "rm", "-f"]:
        return SimpleNamespace(returncode=0, stdout=CONTAINER_ID)
    raise AssertionError(f"unexpected shell call: {argv}")


@pytest.fixture
def mocked_reset(tmp_path, monkeypatch):
    monkeypatch.setenv("GRPO_LAB_BOUNDED_DOCKER", "1")
    FakeEnvironment.created.clear()
    task = {"instance_id": "fastapi_14301", "repo": "tiangolo/fastapi",
            "created_at": "2026-01-01"}
    workspace = tmp_path / "workspace-fixture"
    workspace.mkdir()

    def bootstrap(container_id, repo, log_path, *, created_at):
        assert container_id == CONTAINER_ID
        assert repo == task["repo"]
        assert created_at == task["created_at"]
        MOD.RUNNER.command(["true"])
        log_path.write_text("setup complete\n")

    head_calls = 0
    def command(argv, **kwargs):
        nonlocal head_calls
        if argv == ["true"]:
            return SimpleNamespace(returncode=0, stdout="")
        head_calls += 1
        return SimpleNamespace(returncode=0,
                               stdout=("c" * 40 if head_calls == 1 else "d" * 40) + "\n")

    with patch.object(MOD.RUNNER, "load_task", return_value=task), patch.object(
            MOD.RUNNER, "start_workspace", return_value=workspace), patch.object(
            MOD.RUNNER, "command", side_effect=command), patch.object(
            MOD.RUNNER, "bootstrap", side_effect=bootstrap) as boot, patch.object(
            MOD, "DockerEnvironment", FakeEnvironment), patch.object(
            MOD.subprocess, "run", side_effect=fake_run) as shell:
        yield tmp_path, boot, shell


def test_one_reset_receipt_and_exclusive_output(mocked_reset):
    tmp_path, boot, shell = mocked_reset
    destination = tmp_path / "reset-1"
    receipt = MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                          policy_condition="zero_adapter", policy_version="qat-base",
                          adapter_sha256=None, output_dir=destination)
    assert receipt["status"] == "clean_reset_observed"
    assert receipt["contract_sha256"] == MOD.CONTRACT_SHA256
    assert receipt["container_ttl_seconds"] == 1800
    assert receipt["holder_max_seconds"] == 1700
    assert FakeEnvironment.created[-1].config["container_timeout"] == "1800"
    assert receipt["snapshot_sha256"] == MOD.sha(MOD.ROOT / "data/snapshots/fastapi_14301.tgz")
    assert receipt["snapshot_git_head"] == "c" * 40
    assert receipt["workspace_git_head"] == "d" * 40
    assert receipt["container_git_head"] == "d" * 40
    assert receipt["setup_exit_status"] == 0
    assert receipt["bootstrap_command_returncodes"] == [0]
    assert receipt["external_lease_verification"] == "pending"
    assert receipt["provenance_stage"] == "preliminary_reset_before_first_request"
    assert "first_request_messages_sha256" not in receipt
    assert "first_request_tools_sha256" not in receipt
    assert receipt["docker_argv"][-3:] == [MOD.RUNNER.IMAGE, "sleep", "1800"]
    assert receipt["docker"]["container_id"] == CONTAINER_ID
    assert receipt["docker"]["image_id"] == IMAGE_ID
    assert receipt["setup_log_sha256"] == MOD.sha(destination / "sandbox_setup.log")
    assert receipt["actor_call_count"] == 0
    assert receipt["cleanup_command"] == ["docker", "rm", "-f", CONTAINER_ID]
    assert FakeEnvironment.created[-1].container_id is None  # destructor cannot stop it
    assert boot.call_count == 1
    assert not any(call.args[0][:3] == ["docker", "rm", "-f"] for call in shell.call_args_list)
    assert json.loads((destination / "reset_receipt.json").read_text()) == receipt
    with pytest.raises(FileExistsError):
        MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                    policy_condition="zero_adapter", policy_version="qat-base",
                    adapter_sha256=None, output_dir=destination)


def test_wrong_seed_and_policy_fail_before_side_effect(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        MOD.prepare(case_id="APV2-R3882-BOUNDARY", seed=0,
                    policy_condition="zero_adapter", policy_version="qat-base",
                    adapter_sha256=None, output_dir=tmp_path / "never-created")
    assert not (tmp_path / "never-created").exists()
    with pytest.raises(ValueError, match="adapter SHA256"):
        MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                    policy_condition="nonzero_rank32_qv", policy_version="qat-base",
                    adapter_sha256=None, output_dir=tmp_path / "never-created")


def test_active_contract_drift_fails_before_side_effect(tmp_path):
    altered = tmp_path / "contract.json"
    altered.write_bytes(MOD.CONTRACT.read_bytes() + b"\n")
    with patch.object(MOD, "CONTRACT", altered):
        with pytest.raises(ValueError, match="v3 contract SHA256"):
            MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                        policy_condition="zero_adapter", policy_version="qat-base",
                        adapter_sha256=None, output_dir=tmp_path / "never-created")
    assert not (tmp_path / "never-created").exists()


def test_unbounded_environment_fails_before_docker(tmp_path, monkeypatch):
    monkeypatch.delenv("GRPO_LAB_BOUNDED_DOCKER", raising=False)
    with patch.object(MOD.RUNNER, "load_task", return_value={"instance_id": "fastapi_14301"}), patch.object(
            MOD.RUNNER, "start_workspace", return_value=tmp_path), patch.object(
            MOD.RUNNER, "command", return_value=SimpleNamespace(returncode=0,
                                                                 stdout="c" * 40 + "\n")), patch.object(
            MOD.subprocess, "run") as shell:
        with pytest.raises(ValueError, match="bounded Docker"):
            MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                        policy_condition="zero_adapter", policy_version="qat-base",
                        adapter_sha256=None, output_dir=tmp_path / "unbounded")
    shell.assert_not_called()
    assert (tmp_path / "unbounded/failure.json").is_file()


def test_bootstrap_failure_records_cleanup(mocked_reset):
    tmp_path, _, shell = mocked_reset
    destination = tmp_path / "reset-failure"
    with patch.object(MOD.RUNNER, "bootstrap", side_effect=RuntimeError("setup failed")):
        with pytest.raises(RuntimeError, match="setup failed"):
            MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                        policy_condition="zero_adapter", policy_version="qat-base",
                        adapter_sha256=None, output_dir=destination)
    failure = json.loads((destination / "failure.json").read_text())
    assert failure["cleanup_returncode"] == 0
    assert failure["cleanup_command"] == ["docker", "rm", "-f", CONTAINER_ID]
    assert not (destination / "reset_receipt.json").exists()
    assert any(call.args[0] == ["docker", "rm", "-f", CONTAINER_ID]
               for call in shell.call_args_list)


def test_bootstrap_nonzero_command_cannot_claim_setup_success(mocked_reset):
    tmp_path, _, shell = mocked_reset
    destination = tmp_path / "reset-nonzero"
    calls = 0
    def command(argv, **kwargs):
        nonlocal calls
        if argv == ["true"]:
            return SimpleNamespace(returncode=1, stdout="")
        calls += 1
        return SimpleNamespace(returncode=0, stdout=("c" * 40 if calls == 1 else "d" * 40) + "\n")
    with patch.object(MOD.RUNNER, "command", side_effect=command):
        with pytest.raises(ValueError, match="bootstrap command exit status"):
            MOD.prepare(case_id="APV2-F14301-FIRST", seed=202609281751,
                        policy_condition="zero_adapter", policy_version="qat-base",
                        adapter_sha256=None, output_dir=destination)
    assert not (destination / "reset_receipt.json").exists()
    assert json.loads((destination / "failure.json").read_text())["cleanup_returncode"] == 0
    assert any(call.args[0] == ["docker", "rm", "-f", CONTAINER_ID]
               for call in shell.call_args_list)


def hold_receipt():
    return {"lifecycle_mode": "held_scheduler",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "container_ttl_seconds": 1800, "holder_max_seconds": 1700,
            "docker": {"container_id": CONTAINER_ID, "image_id": IMAGE_ID}}


def test_hold_timeout_cleans_and_records_terminal_state(tmp_path):
    calls = []
    def shell(argv, **kwargs):
        calls.append(argv)
        if argv[:3] == ["docker", "rm", "-f"]:
            return SimpleNamespace(returncode=0)
        if argv[:2] == ["docker", "inspect"]:
            return SimpleNamespace(returncode=1 if any(
                row[:3] == ["docker", "rm", "-f"] for row in calls) else 0)
        raise AssertionError(argv)
    with patch.object(MOD, "docker_inspect", return_value={"running": True}) as inspect, patch.object(
            MOD.subprocess, "run", side_effect=shell), patch.object(
            MOD.time, "monotonic", side_effect=[0, 0, 2]), patch.object(
            MOD.threading.Event, "wait", return_value=None):
        outcome = MOD.hold(hold_receipt(), tmp_path, 1)
    assert inspect.call_count == 2
    assert outcome["reason"] == "timeout"
    assert outcome["status"] == "removed"
    assert outcome["container_absent_after_cleanup"] is True
    assert calls[-2:] == [["docker", "rm", "-f", CONTAINER_ID],
                          ["docker", "inspect", CONTAINER_ID]]
    assert json.loads((tmp_path / "hold_outcome.json").read_text()) == outcome


def test_hold_signal_cleans_and_does_not_claim_live_after_exit(tmp_path):
    callbacks = {}
    def register(kind, callback):
        callbacks[kind] = callback
    def wait_and_signal(_timeout):
        callbacks[MOD.signal.SIGTERM](MOD.signal.SIGTERM, None)
    def shell(argv, **kwargs):
        return SimpleNamespace(returncode=0 if argv[1] == "rm" else 1)
    with patch.object(MOD, "docker_inspect", return_value={"running": True}), patch.object(
            MOD.subprocess, "run", side_effect=shell), patch.object(
            MOD.signal, "signal", side_effect=register), patch.object(
            MOD.signal, "getsignal", return_value=None), patch.object(
            MOD.threading.Event, "wait", side_effect=wait_and_signal):
        outcome = MOD.hold(hold_receipt(), tmp_path, 30)
    assert outcome["reason"] == "signal"
    assert outcome["status"] == "removed"
    assert outcome["container_absent_after_cleanup"] is True
    assert not any(key in outcome for key in ("running", "live"))


def test_hold_rejects_manual_receipt(tmp_path):
    with pytest.raises(ValueError, match="held scheduler"):
        MOD.hold({"lifecycle_mode": "manual_diagnostic"}, tmp_path, 30)


def test_hold_rejects_cap_or_ttl_drift(tmp_path):
    with pytest.raises(ValueError, match="1..1700"):
        MOD.hold(hold_receipt(), tmp_path, 1701)
    changed = hold_receipt()
    changed["container_ttl_seconds"] = 999999
    with pytest.raises(ValueError, match="1..1700"):
        MOD.hold(changed, tmp_path, 30)
