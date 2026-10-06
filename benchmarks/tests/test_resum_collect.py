"""Collector checks around split isolation, provenance, and real capture shape."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_collect as collect


def test_batches_use_disjoint_frozen_training_tasks(tmp_path):
    first = collect.jobs("base", tmp_path)
    second = collect.jobs("update-1", tmp_path)
    assert len(first) == len(second) == 16
    assert {job["task_id"] for job in first}.isdisjoint({job["task_id"] for job in second})
    assert {job["seed"] for job in first} == {42, 43, 44, 45}
    assert all("training_collection" not in str(job["run_dir"]) for job in first)


def test_command_requests_exact_bf16_capture(tmp_path):
    command = collect.run_command(collect.jobs("base", tmp_path)[0],
                                  base_url="http://127.0.0.1:8000/v1")
    assert command[command.index("--model") + 1] == "gemma-4-31b-it"
    assert command[command.index("--history-mode") + 1] == "summary"
    assert command[command.index("--context") + 1] == "32768"
    assert command[command.index("--temperature") + 1] == "1"
    assert command[command.index("--top-p") + 1] == "1"
    assert command[command.index("--tool-timeout-seconds") + 1] == "300"
    assert "--capture-training-data" in command


def write_episode(job, *, model=collect.MODEL, complete=True, eligible=True,
                  grader=True, checkpoint="bf16-revision", policy="base"):
    directory = job["run_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    result = {"status": "complete" if complete else "error", "instance_id": job["task_id"],
              "model": model, "harness": "mini-swe-agent", "context_window": 32768,
              "history_mode": "summary", "max_output_tokens_per_call": 8192,
              "max_steps": 60, "capture_training_data": True, "model_calls": 1,
              "tool_timeout_seconds": 300,
              "sampling": {"seed": job["seed"], "temperature": 1.0, "top_p": 1.0},
              "verification": {"resolved": job["seed"] == 42} if grader else {},
              "grader_version": "grader-v1", "grader_image_id": "sha256:test",
              "model_revision": checkpoint,
              "server_config_sha256": hashlib.sha256(b"{}").hexdigest(),
              "rollout_id": f"{job['task_id']}/{job['seed']}"}
    (directory / "result.json").write_text(json.dumps(result))
    (directory / "server_config.json").write_text("{}")
    prompt, completion = [1, 2], [3, 4]
    logprobs = [{"token": f"token_id:{token}", "logprob": -0.5} for token in completion]
    call = {"task_id": job["task_id"], "rollout_id": result["rollout_id"],
            "segment_index": 0, "request_kind": "agent", "policy_version": policy,
            "policy_base": model, "policy_precision": "bf16" if model == collect.MODEL else "quantized",
            "served_model": model, "checkpoint_id": checkpoint,
            "training_eligible": eligible, "prompt_token_ids": prompt,
            "completion_token_ids": completion, "selected_logprobs": [-0.5, -0.5],
            "sampling": {"temperature": 1.0, "top_p": 1.0},
            "response": {"model": model, "prompt_token_ids": prompt,
                         "choices": [{"logprobs": {"content": logprobs}}]}}
    request = {"request_kind": "agent", "rollout_id": result["rollout_id"],
               "segment_index": 0, "policy_version": policy, "policy_base": model,
               "policy_precision": call["policy_precision"], "checkpoint_id": checkpoint,
               "input_token_ids": prompt}
    (directory / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
    (directory / "context_requests.jsonl").write_text(json.dumps(request) + "\n")


def test_validation_rejects_qat_incomplete_and_missing_grader(tmp_path):
    job = collect.jobs("base", tmp_path)[0]
    write_episode(job)
    collect.validate_episode(job, policy_version="base")
    write_episode(job, model="gemma-4-31b-it-qat-w4a16-ct")
    with pytest.raises(ValueError, match="model"):
        collect.validate_episode(job, policy_version="base")
    write_episode(job, eligible=False)
    with pytest.raises(ValueError, match="ineligible"):
        collect.validate_episode(job, policy_version="base")
    write_episode(job, grader=False)
    with pytest.raises(ValueError, match="grader reward"):
        collect.validate_episode(job, policy_version="base")
    write_episode(job, complete=False)
    with pytest.raises(ValueError, match="status"):
        collect.validate_episode(job, policy_version="base")


def test_partial_episode_requires_explicit_single_retry(tmp_path):
    job = collect.jobs("base", tmp_path)[0]
    write_episode(job, complete=False)
    (tmp_path / "server.json").write_text("{}")
    collect.STOP.clear()
    with pytest.raises(ValueError, match="--retry-partial"):
        collect.collect_one(job, base_url="http://127.0.0.1:8000/v1",
                            server_config=tmp_path / "server.json",
                            timeout_seconds=1, retry_partial=False)


def test_cleanup_only_removes_containers_with_owned_workspace_mount(tmp_path, monkeypatch):
    owned = tmp_path / "base" / "task" / "seed_42"
    foreign = tmp_path / "campaign" / "task" / "seed_42"
    removed = []

    def fake_run(argv, **kwargs):
        if argv[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(argv, 0, "owned\nforeign\n", "")
        if argv[:2] == ["docker", "inspect"]:
            containers = [
                {"Id": "owned", "Mounts": [{"Type": "bind", "Destination": "/workspace",
                                             "Source": str(owned / "workspace")}]},
                {"Id": "foreign", "Mounts": [{"Type": "bind", "Destination": "/workspace",
                                               "Source": str(foreign / "workspace")}]},
            ]
            return subprocess.CompletedProcess(argv, 0, json.dumps(containers), "")
        removed.append(argv[-1])
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(collect.subprocess, "run", fake_run)
    collect.cleanup_owned_containers([owned])
    assert removed == ["owned"]


def test_updated_adapter_collection_requires_explicit_provenance(tmp_path):
    args = argparse.Namespace(batch="update-1", base_url="http://127.0.0.1:8000/v1",
                              output_root=tmp_path, server_config=tmp_path / "server.json",
                              timeout_seconds=1, adapter_alias=None, checkpoint_id=None)
    with pytest.raises(ValueError, match="adapter-alias"):
        collect.collect(args)


def test_server_config_must_identify_unadapted_bf16_base(tmp_path, monkeypatch):
    config_path = tmp_path / "server.json"
    config = {"model_path": str(collect.ROOT / "models" / collect.MODEL),
              "argv": ["vllm", "serve", "--served-model-name", collect.MODEL]}
    config_path.write_text(json.dumps(config))

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({"data": [{"id": collect.MODEL}]}).encode()

    monkeypatch.setattr(collect, "urlopen", lambda *args, **kwargs: Response())
    collect.check_server("http://127.0.0.1:8000/v1", config_path)
    config["argv"].append("--enable-lora")
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="adapter"):
        collect.check_server("http://127.0.0.1:8000/v1", config_path)


def test_prepare_uses_held_out_results_and_action_only_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "base_checkpoint_sha256", lambda _: "a" * 64)
    for job in collect.jobs("base", tmp_path):
        write_episode(job)
    config = tmp_path / "server.json"
    config.write_text("{}")
    collect.save_manifest("base", tmp_path, config, checkpoint_id="bf16-revision")
    output = tmp_path / "rollouts.json"
    collect.prepare(argparse.Namespace(batch="base", output_root=tmp_path,
                                       checkpoint_id="bf16-revision", output=output,
                                       server_config=config, adapter_alias=None))
    records = json.loads(output.read_text())
    assert len(records) == 16
    assert {record["reward"] for record in records} == {0.0, 1.0}
    assert all(record["reward_source"] == "grader:grader-v1" for record in records)
    assert all(record["base_checkpoint_sha256"] == "a" * 64 for record in records)
    assert all(record["segments"][0]["action_mask"] == [False, False, True, True]
               for record in records)
    assert all(record["segments"][0]["old_logprobs"] == [None, None, -0.5, -0.5]
               for record in records)
