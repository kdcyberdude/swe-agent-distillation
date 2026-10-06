"""CPU checks for the unapplied #61 BF16 collection fallback."""

import hashlib
import importlib.util
import json
import argparse
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_base_fastapi_14349_fallback_candidate.patch")
SOURCES = {
    "resum_collect": "071e5b95f146b2e06bc12b59ddaa1654ad385496b3b145bc440c4ae11ee18178",
    "resum_training": "713db91af3091e278d29a1e49cbbacfea8d8699e189e97ad1d548561295521ad",
}


def load_candidate(tmp_path, monkeypatch):
    target = tmp_path / "benchmarks"
    target.mkdir()
    for name, digest in SOURCES.items():
        source = ROOT / "benchmarks" / f"{name}.py"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
        (target / f"{name}.py").write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "--fuzz=0", "-p1", "-d", str(tmp_path),
                    "-i", str(PATCH)], check=True)
    modules = {}
    for name in ("resum_training", "resum_collect"):
        spec = importlib.util.spec_from_file_location(name, target / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "ROOT", ROOT)
        modules[name] = module
    monkeypatch.setattr(modules["resum_collect"], "SPLITS",
                        ROOT / "benchmarks/resum_task_splits.json")
    return modules["resum_training"], modules["resum_collect"]


def test_frozen_membership_seed_and_base_policy(tmp_path, monkeypatch):
    trainer, collect = load_candidate(tmp_path, monkeypatch)
    splits = json.loads(collect.SPLITS.read_text())
    index = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    assert index[60] == "fastapi_14349"
    assert {x["instance_id"] for x in splits["training"]} >= {"fastapi_14349"}
    assert "fastapi_14349" not in {x["instance_id"] for x in splits["validation"]}
    assert "fastapi_14349" not in {x["instance_id"] for x in splits["training_smoke"]}
    output_root = tmp_path / "isolated_collection_fastapi_14349"
    jobs = collect.jobs(collect.SECOND_EXTENSION_BATCH, output_root)
    assert {(x["task_number"], x["task_id"], x["seed"]) for x in jobs} == {
        (61, "fastapi_14349", seed) for seed in (42, 43, 44, 45)}
    assert all(x["run_dir"].is_relative_to(output_root / collect.SECOND_EXTENSION_BATCH)
               for x in jobs)
    assert collect.policy_version(collect.SECOND_EXTENSION_BATCH) == "base"
    assert "fastapi_14349" in trainer.allowed_train_step_tasks()
    command = collect.run_command(jobs[0], base_url="http://127.0.0.1:8000/v1")
    assert "--capture-training-data" in command
    assert "--served-model-alias" not in command and "--policy-version" not in command
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--temperature") + 1] == "1"
    assert command[command.index("--top-p") + 1] == "1"
    assert collect.manifest(collect.SECOND_EXTENSION_BATCH, output_root)["jobs"] == [
        {**job, "run_dir": str(job["run_dir"])} for job in jobs]


def test_split_and_server_guards(tmp_path, monkeypatch):
    trainer, collect = load_candidate(tmp_path, monkeypatch)
    splits = json.loads(collect.SPLITS.read_text())
    split_path = tmp_path / "splits.json"
    monkeypatch.setattr(collect, "SPLITS", split_path)
    splits["validation"].append(next(x for x in splits["training"]
                                     if x["instance_id"] == "fastapi_14349"))
    split_path.write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="distinct frozen training task"):
        collect.jobs(collect.SECOND_EXTENSION_BATCH, tmp_path)
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    (tmp_path / "benchmarks/resum_task_splits.json").write_text(json.dumps(splits))
    assert "fastapi_14349" not in trainer.allowed_train_step_tasks()
    monkeypatch.setattr(collect, "SPLITS", ROOT / "benchmarks/resum_task_splits.json")
    config = tmp_path / "server.json"
    config.write_text(json.dumps({"model_path": str(ROOT / "models" / collect.MODEL),
                                  "argv": ["vllm", "--served-model-name", collect.MODEL,
                                           "--enable-lora"]}))
    with pytest.raises(ValueError, match="must not have an adapter"):
        collect.check_server("http://127.0.0.1:8000/v1", config,
                             batch=collect.SECOND_EXTENSION_BATCH)


def test_exact_capture_rejects_wrong_policy(tmp_path, monkeypatch):
    _, collect = load_candidate(tmp_path, monkeypatch)
    job = collect.jobs(collect.SECOND_EXTENSION_BATCH, tmp_path)[0]
    run_dir = job["run_dir"]
    run_dir.mkdir(parents=True)
    result = {"status": "complete", "instance_id": job["task_id"],
              "model": collect.MODEL, "harness": "mini-swe-agent",
              "context_window": 32768, "history_mode": "summary",
              "max_output_tokens_per_call": 8192, "max_steps": 60,
              "tool_timeout_seconds": 300, "capture_training_data": True,
              "model_calls": 1, "model_revision": "bf16-revision",
              "sampling": {"seed": 42, "temperature": 1.0, "top_p": 1.0},
              "verification": {"resolved": True}, "grader_version": "grader-v1",
              "grader_image_id": "sha256:test"}
    (run_dir / "result.json").write_text(json.dumps(result))
    call = {"training_eligible": True, "policy_version": "base",
            "policy_base": collect.MODEL, "policy_precision": "bf16",
            "served_model": collect.MODEL, "checkpoint_id": "bf16-revision"}
    (run_dir / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
    (run_dir / "context_requests.jsonl").write_text("{}\n")
    collect.validate_episode(job, policy_version="base")
    call["policy_precision"] = "quantized"
    (run_dir / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
    with pytest.raises(ValueError, match="wrong-policy capture"):
        collect.validate_episode(job, policy_version="base")


def test_four_seed_exact_token_preparation(tmp_path, monkeypatch):
    trainer, collect = load_candidate(tmp_path, monkeypatch)
    jobs = collect.jobs(collect.SECOND_EXTENSION_BATCH, tmp_path)
    for job in jobs:
        run_dir = job["run_dir"]
        run_dir.mkdir(parents=True)
        rollout_id = f"{job['task_id']}/{job['seed']}"
        result = {"status": "complete", "instance_id": job["task_id"],
                  "rollout_id": rollout_id, "model": collect.MODEL,
                  "verification": {"resolved": job["seed"] == 42},
                  "grader_version": "test-grader"}
        (run_dir / "result.json").write_text(json.dumps(result))
        identity = {"policy_version": "base", "policy_base": collect.MODEL,
                    "policy_precision": "bf16", "checkpoint_id": "bf16-revision"}
        call = {**identity, "request_kind": "agent", "training_eligible": True,
                "rollout_id": rollout_id, "segment_index": 0,
                "served_model": collect.MODEL, "prompt_token_ids": [1, 2],
                "completion_token_ids": [3], "selected_logprobs": [-0.5],
                "sampling": {"temperature": 1.0, "top_p": 1.0},
                "response": {"model": collect.MODEL, "prompt_token_ids": [1, 2],
                             "choices": [{"logprobs": {"content": [
                                 {"token": "token_id:3", "logprob": -0.5}]}}]}}
        request = {**identity, "request_kind": "agent", "rollout_id": rollout_id,
                   "segment_index": 0, "input_token_ids": [1, 2]}
        (run_dir / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
        (run_dir / "context_requests.jsonl").write_text(json.dumps(request) + "\n")
    output = tmp_path / "prepared.json"
    args = argparse.Namespace(run_dirs=[job["run_dir"] for job in jobs], output=output,
                              policy_version="base", base_checkpoint_sha256="a" * 64)
    trainer.prepare_rollouts(args)
    records = json.loads(output.read_text())
    assert len(records) == 4
    assert {record["reward"] for record in records} == {0.0, 1.0}
    assert all(record["task_id"] == "fastapi_14349" and
               record["policy_checkpoint"] == "bf16-revision" and
               record["base_checkpoint_sha256"] == "a" * 64 and
               record["segments"][0]["input_ids"] == [1, 2, 3] and
               record["segments"][0]["action_mask"] == [False, False, True]
               for record in records)
    call_path = jobs[0]["run_dir"] / "training_calls.jsonl"
    call = json.loads(call_path.read_text())
    call["response"]["choices"][0]["logprobs"]["content"][0]["token"] = "token_id:4"
    call_path.write_text(json.dumps(call) + "\n")
    with pytest.raises(ValueError, match="Completion logprob token ID mismatch"):
        trainer.prepare_rollouts(args)
