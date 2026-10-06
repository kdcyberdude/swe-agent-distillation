"""CPU-only v3 FIRST reset, freeze-order and fail-closed checks."""

import argparse
import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import capture_v3_first as capture
from capture_v2_tokenize import save_json


def reset_fixture() -> dict:
    return {"task_number": 5, "instance_id": "fastapi_14301", "fixed_seed": capture.SEED,
            "snapshot_sha256": "a" * 64, "snapshot_git_head": "a" * 40,
            "workspace_path": "/tmp/reset/workspace",
            "workspace_git_head": "b" * 40, "container_git_head": "b" * 40,
            "container_id": "c" * 64, "image_id": "sha256:" + "d" * 64,
            "docker_argv": ["docker", "run"], "docker_arguments": ["--rm", "--network=none"],
            "setup_log_sha256": "e" * 64,
            "setup_exit_status": 0, "policy_version": "qat-base",
            "actor_call_count": 0,
            "started_utc": "2026-09-28T18:00:00+00:00"}


def test_pre_action_exact_contract_field_names():
    reset = reset_fixture()
    request = {"messages": [{"role": "user", "content": "task"}], "tools": [{"name": "bash"}]}
    manifest = dict(reset)
    for key in ("messages", "tools"):
        manifest[f"first_request_{key}_sha256"] = capture.digest(json.dumps(
            request[key], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
    capture.validate_pre_action_manifest(manifest, reset, request)
    del manifest["container_id"]
    with pytest.raises(ValueError, match="exact v3"):
        capture.validate_pre_action_manifest(manifest, reset, request)


def test_holder_requires_external_docker_lease(tmp_path):
    unit = "grpo-lab-apv3reset5first0.service"
    row = {"id": "APV3RESET5FIRST0", "unit": unit, "docker_slots": 1,
           "main_pid_at_launch": "99", "artifact_root": str(tmp_path),
           "started_utc": "2026-09-28T18:00:00+00:00"}
    state = {"leases": [row], "active_lab_jobs": [dict(row)]}
    assert capture.validate_holder_lease(state, unit, 99, tmp_path) == row
    state["active_lab_jobs"][0]["docker_slots"] = 0
    with pytest.raises(ValueError, match="external Docker lease"):
        capture.validate_holder_lease(state, unit, 99, tmp_path)


def test_dry_default_agent_observes_first_query_without_http_or_docker(tmp_path, monkeypatch):
    reset_path = tmp_path / "reset_receipt.json"
    reset_path.write_text(json.dumps(reset_fixture()))
    output = tmp_path / "observed.json"
    import subprocess
    original_run = subprocess.run
    def forbid_docker(*args, **kwargs):
        if args and args[0] and args[0][0] == "docker":
            raise AssertionError("dry observer attempted Docker")
        return original_run(*args, **kwargs)
    monkeypatch.setattr(subprocess, "run", forbid_docker)
    sys.path.insert(0, str(capture.ROOT / "benchmarks/vendor/mini-swe-agent/src"))
    from minisweagent.environments.docker import DockerEnvironment
    cleanup_ids = []
    monkeypatch.setattr(DockerEnvironment, "cleanup",
                        lambda self: cleanup_ids.append(getattr(self, "container_id", None)))
    capture.dry_observe_first(reset_path, output, "http://127.0.0.1:8021/v1")
    row = json.loads(output.read_text())
    assert row["status"] == "first_query_intercepted_before_http"
    assert len(row["raw_agent_messages"]) == 2
    assert row["messages"] and row["tools"]
    assert row["model_kwargs"]["seed"] == capture.SEED
    assert set(row["model_kwargs"]) == capture.REQUEST_CONTROL_KEYS
    assert cleanup_ids and all(container_id is None for container_id in cleanup_ids)


def test_unexpected_model_control_is_rejected_without_persisting_secret():
    controls = {key: None for key in capture.REQUEST_CONTROL_KEYS}
    controls["api_key"] = "sensitive"
    with pytest.raises(ValueError, match="unexpected model request control names"):
        capture.observed_controls(controls)


def test_actor_request_mismatch_fails_closed():
    case = capture.validate_manifest(capture.DEFAULT_MANIFEST.read_bytes())[0]
    request = capture.chat_request(case)
    request["parallel_tool_calls"] = True
    observed = {"model_name": "hosted_vllm/" + request["model"],
                "model_kwargs": {"api_base": "http://127.0.0.1:8021/v1",
                                 "drop_params": True, "timeout": 86400,
                                 "max_tokens": 1024, "temperature": 1,
                                 "top_p": 1, "seed": capture.SEED,
                                 "logprobs": True, "top_logprobs": 0,
                                 "parallel_tool_calls": True,
                                 "extra_body": {"return_token_ids": True,
                                                "return_tokens_as_token_ids": True,
                                                "top_k": 0}}}
    capture.validate_actor_request(observed, request, case["tokenize_request"],
                                   "http://127.0.0.1:8021/v1")
    request["seed"] += 1
    with pytest.raises(ValueError, match="chat request differs"):
        capture.validate_actor_request(observed, request, case["tokenize_request"],
                                       "http://127.0.0.1:8021/v1")


def test_reset_must_be_preliminary_and_post_bootstrap(tmp_path, monkeypatch):
    reset_dir = tmp_path / "reset"
    reset_dir.mkdir()
    workspace = reset_dir / "workspace"
    workspace.mkdir()
    setup = reset_dir / "sandbox_setup.log"
    setup.write_text("setup complete\n")
    reset = {**reset_fixture(), "status": "clean_reset_observed",
             "provenance_stage": "preliminary_reset_before_first_request",
             "external_lease_verification": "pending", "lifecycle_mode": "held_scheduler",
             "case_id": capture.CASE_ID, "seed": capture.SEED,
             "policy_condition": "zero_adapter", "adapter_sha256": None,
             "contract_sha256": capture.CONTRACT_SHA256,
             "workspace_path": str(workspace), "setup_status": "completed",
             "bootstrap_command_returncodes": [0, 0],
             "container_ttl_seconds": 1800, "holder_max_seconds": 1700,
             "setup_log_path": str(setup), "source_sha256": {
                 "grpo_workstation_lab/configs/action_parity_contract_v3.json": capture.CONTRACT_SHA256},
             "docker": {"container_id": "c" * 64, "image_id": "sha256:" + "d" * 64,
                        "image_tag": "example:tag"}}
    reset["docker_argv"] = ["docker", "run", "example:tag", "sleep", "1800"]
    receipt = reset_dir / "reset_receipt.json"
    receipt.write_text(json.dumps(reset))
    original_sha = capture.sha
    monkeypatch.setattr(capture, "sha", lambda path: (
        capture.CONTRACT_SHA256 if path == capture.CONTRACT else
        reset["snapshot_sha256"] if path.name == "fastapi_14301.tgz" else
        reset["setup_log_sha256"] if path == setup else original_sha(path)))
    selected, file_sha = capture.validate_reset(receipt)
    assert selected == reset and file_sha == capture.digest(receipt.read_bytes())
    reset["container_git_head"] = "f" * 40
    receipt.write_text(json.dumps(reset))
    with pytest.raises(ValueError, match="reset source"):
        capture.validate_reset(receipt)


@pytest.mark.parametrize("generated_count,candidate_diff", [(16, False), (15, False), (16, True)])
def test_freeze_precedes_chat_and_records_natural_length(tmp_path, monkeypatch,
                                                        generated_count, candidate_diff):
    reset = reset_fixture()
    receipt_path = tmp_path / "reset_receipt.json"
    receipt_path.write_text("preliminary reset\n")
    reset_sha = capture.digest(receipt_path.read_bytes())
    monkeypatch.setattr(capture, "validate_reset", lambda path: (reset, reset_sha))
    holder = {"unit": "grpo-lab-apv3reset5first0.service", "pid": 99,
              "container_id": reset["container_id"], "workspace_git_head": reset["workspace_git_head"]}
    monkeypatch.setattr(capture, "holder_identity", lambda *args: holder)
    case = capture.validate_manifest(capture.DEFAULT_MANIFEST.read_bytes())[0]
    live_ids = case["prompt_token_ids"] if not candidate_diff else [11, 12, 13]

    def fake_observe(reset_path, output_path, base_url, reset):
        row = {"status": "first_query_intercepted_before_http", "case_id": capture.CASE_ID,
               "seed": capture.SEED, "reset_receipt_sha256": reset_sha,
               "messages": (case["tokenize_request"]["messages"] if not candidate_diff else
                            [{"role": "system", "content": "live first"},
                             {"role": "user", "content": "changed task"}]),
               "tools": case["tokenize_request"]["tools"],
               "model_name": "hosted_vllm/" + case["tokenize_request"]["model"],
               "model_kwargs": {"api_base": base_url, "drop_params": True,
                                "timeout": 86400, "max_tokens": 1024,
                                "temperature": 1, "top_p": 1, "seed": capture.SEED,
                                "logprobs": True, "top_logprobs": 0,
                                "parallel_tool_calls": True,
                                "extra_body": {"return_token_ids": True,
                                               "return_tokens_as_token_ids": True,
                                               "top_k": 0}}}
        save_json(output_path, row)
        return row

    monkeypatch.setattr(capture, "observe_first", fake_observe)

    def fake_snapshot(name, args, directory):
        identity = {"name": name}
        save_json(directory / name, identity)
        return identity

    monkeypatch.setattr(capture, "snapshot", fake_snapshot)
    monkeypatch.setattr(capture, "compare", lambda before, after: {"status": "stable_process_configuration"})
    calls = []

    def fake_post(url, body, timeout):
        calls.append(url)
        if url.endswith("/tokenize"):
            return 200, json.dumps({"count": len(live_ids),
                                    "max_model_len": 65536,
                                    "tokens": live_ids}).encode()
        frozen = json.loads((args.output_dir / "input_manifest.json").read_text())
        assert frozen["reset_receipt_sha256"] == reset_sha
        assert frozen["container_id"] == reset["container_id"]
        assert frozen["first_request_messages_sha256"]
        assert frozen["first_request_tools_sha256"]
        assert frozen["v2_candidate_ids_match_live"] is (not candidate_diff)
        assert frozen["v2_candidate_request_matches_observed"] is (not candidate_diff)
        assert json.loads(body)["messages"] == frozen["messages"]
        assert json.loads(body)["tools"] == frozen["tools"]
        generated = [42] * generated_count
        return 200, json.dumps({"model": "gemma-4-31b-it-qat-w4a16-ct",
                                "prompt_token_ids": live_ids,
                                "choices": [{"index": 0, "token_ids": generated,
                                             "finish_reason": "tool_calls",
                                             "logprobs": {"content": [
                                                 {"token": "token_id:42", "logprob": -1.0}
                                                 for _ in generated]}}],
                                "usage": {"prompt_tokens": len(live_ids),
                                          "completion_tokens": generated_count}}).encode()

    monkeypatch.setattr(capture, "post", fake_post)
    args = argparse.Namespace(reset_receipt=receipt_path, holder_unit=holder["unit"],
                              manifest=capture.DEFAULT_MANIFEST,
                              base_url="http://127.0.0.1:8021/v1",
                              server_config=LAB / "experiments/APV2SERVE0/server_config.json",
                              unit="grpo-lab-apv2serve0.service", expected_workers=3,
                              expected_gpu_uuid=["a", "b", "c"], timeout=1,
                              output_dir=tmp_path / "capture")
    result = capture.capture(args)
    captured = json.loads(result.read_text())
    assert captured["action"]["generated_token_ids"] == [42] * generated_count
    assert captured["natural_action_token_count"] == generated_count
    assert captured["action"]["prompt_token_ids"] == live_ids
    assert captured["meets_v3_natural_16_token_coverage"] is (generated_count >= 16)
    assert calls == ["http://127.0.0.1:8021/tokenize",
                     "http://127.0.0.1:8021/v1/chat/completions"]
