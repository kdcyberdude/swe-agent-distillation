"""Checks for the opt-in updated-policy alias and provenance path."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_collect as collect
import resum_context as context_module
from resum_training import request_compaction_map
from test_resum_context import FakeContext, full_messages, interaction
from test_resum_collect import write_episode


def test_context_tokenizes_policy_and_summary_with_distinct_aliases(tmp_path, monkeypatch):
    requests = []

    def fake_urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"count": 1, "tokens": [7]}).encode())

    monkeypatch.setattr(context_module, "urlopen", fake_urlopen)
    manager = context_module.ContextManager(
        model="gemma-update-1", policy_base=collect.MODEL,
        summary_model=collect.MODEL, policy_version="update-1",
        checkpoint_id="a" * 64, summary_checkpoint_id="base-revision",
        tokenize_base="http://localhost:8000/v1", run_dir=tmp_path,
        mode="summary", context=32768, max_output_tokens=8192,
        threshold=24576, summary_max_tokens=2048,
        temperature=1, top_p=1, seed=42,
        tool_schema={"type": "function", "function": {"name": "bash"}},
        prepare_messages=lambda messages: messages,
        model_query=lambda messages, max_tokens: None,
        summary_query=lambda messages, max_tokens: None)
    messages = [{"role": "user", "content": "x"}]
    manager.tokenize(messages, tools=True)
    manager.tokenize(messages, tools=False)
    assert requests[0]["model"] == "gemma-update-1"
    assert requests[1]["model"] == collect.MODEL
    assert requests[1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_rejected_summary_keeps_frozen_alias_without_extra_training_segment(tmp_path, monkeypatch):
    monkeypatch.setattr(context_module.time, "sleep", lambda seconds: None)
    responses = iter([
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="<thought>bad"),
                                                finish_reason="length")],
                        usage=SimpleNamespace(completion_tokens=300)),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Verified paths and tests."),
                                                finish_reason="stop")],
                        usage=SimpleNamespace(completion_tokens=9)),
    ])
    manager = FakeContext(
        model="gemma-update-1", policy_base=collect.MODEL, summary_model=collect.MODEL,
        policy_version="update-1", checkpoint_id="a" * 64,
        summary_checkpoint_id="base-revision", task_id="task", rollout_id="task/run",
        tokenize_base="http://localhost:8000/v1", run_dir=tmp_path,
        mode="summary", context=5000, max_output_tokens=500,
        threshold=700, summary_max_tokens=300,
        temperature=1, top_p=1, seed=42, tool_schema=None,
        prepare_messages=lambda messages: messages,
        model_query=lambda messages, max_tokens: None,
        summary_query=lambda messages, max_tokens: next(responses), safety_margin=20)
    full = full_messages(interaction(0))
    manager._summarize(full, full[2:], source_end=len(full))
    records = [json.loads(line) for line in (tmp_path / "context_requests.jsonl").read_text().splitlines()]
    assert [record["request_kind"] for record in records] == ["summary_rejected", "summary"]
    assert all(record["served_model"] == collect.MODEL and
               record["checkpoint_id"] == "base-revision" and
               record["policy_base"] == collect.MODEL for record in records)
    agent = {"request_kind": "agent", "rollout_id": "task/run", "segment_index": 0}
    assert request_compaction_map(records + [agent])[("task/run", 0)][1] == 1
    assert manager.summary == "Verified paths and tests."


def test_collector_checks_loaded_adapter_sha_and_both_server_aliases(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file

    alias = "gemma-update-1"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"
    name = "base_model.model.layers.0.self_attn.q_proj.lora_A.weight"
    tensor = torch.tensor([[1.0, 2.0]], dtype=torch.float32)
    save_file({name: tensor}, weights)
    digest = hashlib.sha256()
    digest.update(name.encode())
    digest.update(tensor.contiguous().numpy().tobytes())
    sha = digest.hexdigest()
    file_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    assert sha != file_sha
    (adapter / "adapter_manifest.json").write_text(json.dumps({
        "tensor_sha256": sha, "safetensors_file_sha256": file_sha}))
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64}))
    (adapter / "training_state.json").write_text(json.dumps({
        "policy_version": "update-1", "adapter_sha256": sha, "rank": 32, "alpha": 64}))
    config = tmp_path / "server.json"
    config.write_text(json.dumps({
        "model_path": str(collect.ROOT / "models" / collect.MODEL),
        "argv": ["vllm", "serve", "--served-model-name", collect.MODEL,
                 "--enable-lora", "--max-lora-rank", "32",
                 "--lora-modules", f"{alias}={adapter}"],
    }))

    def fake_urlopen(url, timeout):
        return io.BytesIO(json.dumps({"data": [{"id": collect.MODEL}, {"id": alias}]}).encode())

    monkeypatch.setattr(collect, "urlopen", fake_urlopen)
    collect.check_server("http://localhost:8000/v1", config, batch="update-1",
                         adapter_alias=alias, checkpoint_id=sha)
    server = json.loads(config.read_text())
    server["argv"][server["argv"].index("--max-lora-rank") + 1] = "16"
    config.write_text(json.dumps(server))
    with pytest.raises(ValueError, match="rank-32"):
        collect.check_server("http://localhost:8000/v1", config, batch="update-1",
                             adapter_alias=alias, checkpoint_id=sha)
    server["argv"][server["argv"].index("--max-lora-rank") + 1] = "32"
    config.write_text(json.dumps(server))
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 32}))
    with pytest.raises(ValueError, match="rank/alpha"):
        collect.check_server("http://localhost:8000/v1", config, batch="update-1",
                             adapter_alias=alias, checkpoint_id=sha)
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64}))
    with pytest.raises(ValueError, match="training state"):
        collect.check_server("http://localhost:8000/v1", config, batch="update-1",
                             adapter_alias=alias, checkpoint_id="0" * 64)
    weights.write_bytes(weights.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="file checksum"):
        collect.check_server("http://localhost:8000/v1", config, batch="update-1",
                             adapter_alias=alias, checkpoint_id=sha)


def test_updated_command_and_capture_preserve_base_identity(tmp_path):
    job = collect.jobs("update-1", tmp_path)[0]
    alias = "gemma-update-1"
    sha = "a" * 64
    command = collect.run_command(job, base_url="http://localhost:8000/v1",
                                  adapter_alias=alias, checkpoint_id=sha)
    assert command[command.index("--model") + 1] == collect.MODEL
    assert command[command.index("--served-model-alias") + 1] == alias
    assert command[command.index("--summary-model-alias") + 1] == collect.MODEL
    assert command[command.index("--policy-checkpoint") + 1] == sha
    write_episode(job, checkpoint=sha, policy="update-1")
    directory = job["run_dir"]
    result_path = directory / "result.json"
    result = json.loads(result_path.read_text())
    result.update(policy_version="update-1", policy_checkpoint=sha,
                  served_model_alias=alias, summary_model_alias=collect.MODEL)
    result_path.write_text(json.dumps(result))
    call_path = directory / "training_calls.jsonl"
    call = json.loads(call_path.read_text())
    call["served_model"] = alias
    call["response"]["model"] = alias
    call_path.write_text(json.dumps(call) + "\n")
    collect.validate_episode(job, policy_version="update-1", checkpoint_id=sha,
                             served_alias=alias)
    result["summary_model_alias"] = alias
    result_path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="frozen summary"):
        collect.validate_episode(job, policy_version="update-1", checkpoint_id=sha,
                                 served_alias=alias)


def test_updated_runner_requires_explicit_frozen_summary_alias():
    run_one = Path(__file__).resolve().parents[1] / "run_one.py"
    command = [sys.executable, str(run_one), "--model", collect.MODEL,
               "--harness", "mini-swe-agent", "--instance", "rich_3067",
               "--base-url", "http://localhost:8000/v1", "--history-mode", "summary",
               "--policy-version", "update-1", "--served-model-alias", "gemma-update-1",
               "--policy-checkpoint", "a" * 64]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 2
    assert "frozen same-model base" in result.stderr
