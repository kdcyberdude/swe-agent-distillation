"""CPU-only checks for the unapplied #129 BF16 collection extension."""

import hashlib
import importlib.util
import json
import argparse
from pathlib import Path
import subprocess
import sys

import pytest



ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).with_name("resum_base_rich_4079_extension_candidate.patch")
SOURCE_HASHES = {
    "resum_collect.py": "5ca18384e46b51264ddb8a7afee253fb940b80033658642add3799b0df04ba7d",
    "resum_training.py": "b19f10d4da1818cac906b89b5da9df3cac9cc8c5e77c07762f7f85a7179b05bd",
}


def write_episode(job):
    directory = job["run_dir"]
    directory.mkdir(parents=True, exist_ok=True)
    result = {"status": "complete", "instance_id": job["task_id"],
              "model": "gemma-4-31b-it", "harness": "mini-swe-agent",
              "context_window": 32768, "history_mode": "summary",
              "max_output_tokens_per_call": 8192, "max_steps": 60,
              "tool_timeout_seconds": 300, "capture_training_data": True,
              "model_calls": 1, "model_revision": "bf16-revision",
              "sampling": {"seed": job["seed"], "temperature": 1.0, "top_p": 1.0},
              "verification": {"resolved": True}, "grader_version": "test-grader",
              "grader_image_id": "sha256:test",
              "server_config_sha256": hashlib.sha256(b"{}").hexdigest()}
    (directory / "result.json").write_text(json.dumps(result))
    (directory / "server_config.json").write_text("{}")
    call = {"training_eligible": True, "policy_version": "base",
            "policy_base": "gemma-4-31b-it", "policy_precision": "bf16",
            "served_model": "gemma-4-31b-it", "checkpoint_id": "bf16-revision"}
    (directory / "training_calls.jsonl").write_text(json.dumps(call) + "\n")
    (directory / "context_requests.jsonl").write_text("{}\n")


def load_candidate(tmp_path, monkeypatch):
    target = tmp_path / "benchmarks"
    target.mkdir()
    for name, digest in SOURCE_HASHES.items():
        source = ROOT / "benchmarks" / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest
        (target / name).write_bytes(source.read_bytes())
    subprocess.run(["patch", "-s", "-p1", "-d", str(tmp_path), "-i", str(PATCH)], check=True)
    modules = []
    for name in ("resum_training", "resum_collect"):
        spec = importlib.util.spec_from_file_location(name, target / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        monkeypatch.setattr(module, "ROOT", ROOT)
        if name == "resum_collect":
            monkeypatch.setattr(module, "SPLITS", ROOT / "benchmarks/resum_task_splits.json")
        modules.append(module)
    return modules[0], modules[1]


def test_extension_is_exact_training_task_and_distinct_manifest(tmp_path, monkeypatch):
    trainer, collect = load_candidate(tmp_path, monkeypatch)
    extension = collect.jobs(collect.EXTENSION_BATCH, tmp_path / "new_collection")
    base = collect.jobs("base", tmp_path / "new_collection")
    update = collect.jobs("update-1", tmp_path / "new_collection")
    assert len(extension) == 4
    assert {(job["task_number"], job["task_id"]) for job in extension} == {(129, "rich_4079")}
    assert {job["seed"] for job in extension} == {42, 43, 44, 45}
    assert {job["task_id"] for job in extension}.isdisjoint(
        {job["task_id"] for job in base + update})
    assert all(job["run_dir"].parts[-3] == collect.EXTENSION_BATCH for job in extension)
    assert len(base) == len(update) == 16
    assert collect.policy_version("base") == collect.policy_version(collect.EXTENSION_BATCH) == "base"
    assert collect.policy_version("update-1") == "update-1"
    assert trainer.allowed_train_step_tasks() == (
        {x["instance_id"] for x in json.loads(collect.SPLITS.read_text())["training_smoke"]}
        | {"rich_4079"})
    command = collect.run_command(extension[0], base_url="http://127.0.0.1:8000/v1")
    assert "--capture-training-data" in command
    assert "--policy-version" not in command
    assert "--served-model-alias" not in command
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--temperature") + 1] == "1"
    assert command[command.index("--top-p") + 1] == "1"
    assert collect.manifest(collect.EXTENSION_BATCH, tmp_path / "new_collection")["jobs"] == [
        {**job, "run_dir": str(job["run_dir"])} for job in extension]


def test_extension_requires_frozen_training_membership(tmp_path, monkeypatch):
    trainer, collect = load_candidate(tmp_path, monkeypatch)
    splits = json.loads(collect.SPLITS.read_text())
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps(splits))
    monkeypatch.setattr(collect, "SPLITS", split_path)
    splits["training"] = [x for x in splits["training"] if x["instance_id"] != "rich_4079"]
    split_path.write_text(json.dumps(splits))
    with pytest.raises(ValueError, match="distinct frozen training task"):
        collect.jobs(collect.EXTENSION_BATCH, tmp_path)
    monkeypatch.setattr(trainer, "ROOT", tmp_path)
    (tmp_path / "benchmarks" / "resum_task_splits.json").write_text(json.dumps(splits))
    assert "rich_4079" not in trainer.allowed_train_step_tasks()


def test_extension_server_uses_base_policy_gate(tmp_path, monkeypatch):
    _, collect = load_candidate(tmp_path, monkeypatch)
    config = tmp_path / "server.json"
    model_dir = ROOT / "models" / collect.MODEL
    config.write_text(json.dumps({"model_path": str(model_dir),
                                  "argv": ["vllm", "--served-model-name", collect.MODEL]}))

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({"data": [{"id": collect.MODEL}]}).encode()

    monkeypatch.setattr(collect, "urlopen", lambda *args, **kwargs: Response())
    collect.check_server("http://127.0.0.1:8000/v1", config, batch=collect.EXTENSION_BATCH)
    data = json.loads(config.read_text())
    data["argv"].append("--enable-lora")
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="must not have an adapter"):
        collect.check_server("http://127.0.0.1:8000/v1", config,
                             batch=collect.EXTENSION_BATCH)


def test_extension_reuses_exact_base_capture_and_prepares_base_policy(tmp_path, monkeypatch):
    _, collect = load_candidate(tmp_path, monkeypatch)
    output_root = tmp_path / "new_collection"
    jobs = collect.jobs(collect.EXTENSION_BATCH, output_root)
    config = tmp_path / "server.json"
    config.write_text("{}")
    monkeypatch.setattr(collect, "base_checkpoint_sha256", lambda _: "a" * 64)
    for job in jobs:
        write_episode(job)
        assert collect.collect_one(job, base_url="http://127.0.0.1:8000/v1",
                                   server_config=config, timeout_seconds=1,
                                   retry_partial=False)["status"] == "reused"
    capture_path = jobs[0]["run_dir"] / "training_calls.jsonl"
    capture = json.loads(capture_path.read_text())
    capture["policy_precision"] = "quantized"
    capture_path.write_text(json.dumps(capture) + "\n")
    with pytest.raises(ValueError, match="wrong-policy capture"):
        collect.collect_one(jobs[0], base_url="http://127.0.0.1:8000/v1",
                            server_config=config, timeout_seconds=1,
                            retry_partial=False)
    write_episode(jobs[0])
    collect.save_manifest(collect.EXTENSION_BATCH, output_root, config,
                          checkpoint_id="bf16-revision")
    assert not (output_root / "base" / "collection_manifest.json").exists()
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        Path(command[command.index("--output") + 1]).write_text("[]")

    monkeypatch.setattr(collect.subprocess, "run", fake_run)
    output = output_root / collect.EXTENSION_BATCH / "prepared_rollouts.json"
    collect.prepare(argparse.Namespace(batch=collect.EXTENSION_BATCH,
                                       output_root=output_root, checkpoint_id="bf16-revision",
                                       output=output, server_config=config, adapter_alias=None))
    assert output.read_text() == "[]"
    assert commands[0][commands[0].index("--policy-version") + 1] == "base"
    assert commands[0][-4:] == [str(job["run_dir"]) for job in jobs]
