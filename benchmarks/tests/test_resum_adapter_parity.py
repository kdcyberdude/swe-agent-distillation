"""CPU checks for the opt-in adapter serving parity gate."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resum_adapter_parity as parity
from resum_training import base_checkpoint_sha256


def fixture(tmp_path):
    import torch
    from safetensors.torch import save_file

    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"x": "model-1.safetensors"}}))
    (base / "model-1.safetensors").write_bytes(b"tiny base fixture")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    name = "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"
    value = torch.tensor([[1.0, 2.0]])
    save_file({name: value}, adapter / "adapter_model.safetensors")
    tensor_sha = hashlib.sha256(name.encode() + value.numpy().tobytes()).hexdigest()
    file_sha = parity.file_sha256(adapter / "adapter_model.safetensors")
    (adapter / "adapter_manifest.json").write_text(json.dumps({
        "tensor_sha256": tensor_sha, "safetensors_file_sha256": file_sha}))
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": str(base), "r": 32, "lora_alpha": 64}))
    (adapter / "training_state.json").write_text(json.dumps({
        "base_model": "gemma-4-31b-it", "base_precision": "bf16",
        "base_checkpoint_sha256": base_checkpoint_sha256(base),
        "adapter_sha256": tensor_sha, "rank": 32, "alpha": 64}))
    alias = "gemma-update-1"
    server = tmp_path / "server.json"
    server.write_text(json.dumps({"model_path": str(base), "argv": [
        "vllm", "serve", "--served-model-name", "gemma-4-31b-it",
        "--enable-lora", "--max-lora-rank", "32", "--lora-modules",
        f"{alias}={adapter}"]}))
    capture = tmp_path / "hf.json"
    capture.write_text(json.dumps({**parity.provenance(base, adapter),
        "input_ids": [2, 105, 107, 106], "positions": [2, 3],
        "hf_logprobs": [-1.0, -2.0], "hf_dtype": "torch.bfloat16"}))
    return base, adapter, server, capture, alias


def test_gate_scores_exact_token_ids_and_writes_artifact(tmp_path, monkeypatch):
    base, adapter, server, capture, alias = fixture(tmp_path)
    sent = []

    def fake_urlopen(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(json.dumps({"data": [{"id": alias}]}).encode())
        sent.append(json.loads(request.data))
        return io.BytesIO(json.dumps({"id": "cmpl-test", "model": alias, "choices": [{
            "prompt_token_ids": [2, 105, 107, 106], "token_ids": [],
            "logprobs": {"token_logprobs": [None, -4, -1.01, -1.98]}}]}).encode())

    monkeypatch.setattr(parity, "urlopen", fake_urlopen)
    output = tmp_path / "gate.json"
    result = parity.check(base=base, adapter=adapter, server_config=server,
                          capture_path=capture, base_url="http://127.0.0.1:8000/v1",
                          alias=alias, output=output, mean_limit=.02, max_limit=.03)
    assert result["passed"]
    assert json.loads(output.read_text())["adapter_sha256"] == result["adapter_sha256"]
    assert result["extra_generated_token_ids"] == []
    assert sent[0]["prompt"] == [2, 105, 107, 106]
    assert sent[0]["max_tokens"] == 0 and sent[0]["add_special_tokens"] is False
    assert sent[0]["prompt_logprobs"] == 1


def test_gate_rejects_wrong_provenance_before_network(tmp_path, monkeypatch):
    base, adapter, server, capture, alias = fixture(tmp_path)
    state = json.loads((adapter / "training_state.json").read_text())
    state["base_checkpoint_sha256"] = "0" * 64
    (adapter / "training_state.json").write_text(json.dumps(state))
    monkeypatch.setattr(parity, "urlopen", lambda *args, **kwargs: pytest.fail("network called"))
    with pytest.raises(ValueError, match="base checkpoint digest"):
        parity.check(base=base, adapter=adapter, server_config=server,
                     capture_path=capture, base_url="http://localhost:8000", alias=alias,
                     output=tmp_path / "gate.json", mean_limit=.02, max_limit=.03)


def test_gate_ignores_one_generated_token_but_records_it(tmp_path, monkeypatch):
    base, adapter, server, capture, alias = fixture(tmp_path)

    def fake_urlopen(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(json.dumps({"data": [{"id": alias}]}).encode())
        return io.BytesIO(json.dumps({"model": alias, "choices": [{
            "prompt_token_ids": [2, 105, 107, 106], "token_ids": [240017],
            "logprobs": {"token_logprobs": [None, -4, -1.01, -1.98]}}]}).encode())

    monkeypatch.setattr(parity, "urlopen", fake_urlopen)
    output = tmp_path / "gate.json"
    result = parity.check(base=base, adapter=adapter, server_config=server,
                          capture_path=capture, base_url="http://127.0.0.1:8000/v1",
                          alias=alias, output=output, mean_limit=.02, max_limit=.03)
    assert result["passed"]
    assert result["vllm_logprobs"] == [-1.01, -1.98]
    assert json.loads(output.read_text())["extra_generated_token_ids"] == [240017]


def test_parser_rejects_two_generated_tokens_and_wrong_prompt_logprob_length():
    response = {"model": "adapter", "choices": [{
        "prompt_token_ids": [2, 105], "token_ids": [3, 4],
        "logprobs": {"token_logprobs": [None, -1.]}}]}
    with pytest.raises(ValueError, match="more than one generated token"):
        parity.parse_vllm(response, alias="adapter", ids=[2, 105], positions=[1])
    response["choices"][0]["token_ids"] = [3]
    response["choices"][0]["logprobs"]["token_logprobs"].append(-2.)
    with pytest.raises(ValueError, match="one prompt logprob per token"):
        parity.parse_vllm(response, alias="adapter", ids=[2, 105], positions=[1])


def test_gate_rejects_retokenized_response_and_bad_hf_identity(tmp_path, monkeypatch):
    base, adapter, server, capture, alias = fixture(tmp_path)
    identity = parity.provenance(base, adapter, server)
    record = json.loads(capture.read_text())
    record["adapter_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="adapter_sha256"):
        parity.validate_capture(record, identity)
    with pytest.raises(ValueError, match="exact prompt token IDs"):
        parity.parse_vllm({"model": alias, "choices": [{"prompt_token_ids": [2, 3],
            "token_ids": [], "logprobs": {"token_logprobs": [None, -.1]}}]},
            alias=alias, ids=[2, 105], positions=[1])


def test_gate_records_numeric_failure(tmp_path, monkeypatch):
    base, adapter, server, capture, alias = fixture(tmp_path)

    def fake_urlopen(request, timeout):
        if isinstance(request, str):
            return io.BytesIO(json.dumps({"data": [{"id": alias}]}).encode())
        return io.BytesIO(json.dumps({"model": alias, "choices": [{
            "prompt_token_ids": [2, 105, 107, 106], "token_ids": [],
            "logprobs": {"token_logprobs": [None, -4, -1.0, -2.5]}}]}).encode())

    monkeypatch.setattr(parity, "urlopen", fake_urlopen)
    output = tmp_path / "gate.json"
    result = parity.check(base=base, adapter=adapter, server_config=server,
                          capture_path=capture, base_url="http://localhost:8000",
                          alias=alias, output=output, mean_limit=.1, max_limit=.2)
    assert result["passed"] is False
    assert json.loads(output.read_text())["max_absolute_error"] == .5


def test_hf_capture_scores_preceding_positions(tmp_path):
    import torch
    from types import SimpleNamespace

    base, adapter, _, _, _ = fixture(tmp_path)

    class MockCudaHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
            self.weight = SimpleNamespace(device=torch.device("cuda:0"))

        def forward(self, states):
            return self.linear(states)

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_model = torch.nn.Embedding(4, 4, dtype=torch.bfloat16)
            self.lm_head = MockCudaHead()
            self.config = type("Config", (), {"final_logit_softcapping": None})()
            self.training_during_forward = None

        def forward(self, ids):
            self.training_during_forward = self.training
            return self.text_model(ids)

    policy = TinyPolicy()
    assert next(policy.parameters()).device.type == "cpu"
    real_tensor = torch.tensor
    requested_devices = []

    def cpu_tensor(data, *args, **kwargs):
        requested_devices.append(kwargs.get("device"))
        if kwargs.get("device") == torch.device("cuda:0"):
            kwargs["device"] = "cpu"
        return real_tensor(data, *args, **kwargs)

    output = tmp_path / "capture.json"
    from unittest.mock import patch
    with patch.object(torch, "tensor", side_effect=cpu_tensor):
        parity.write_hf_capture(policy, base=base, adapter=adapter,
                                input_ids=[0, 1, 2], positions=[1, 2], output=output)
    assert requested_devices[:2] == [torch.device("cuda:0")] * 2
    record = json.loads(output.read_text())
    logits = policy.lm_head(policy.text_model(torch.tensor([0, 1]))).float()
    expected = torch.log_softmax(logits, dim=-1)[range(2), torch.tensor([1, 2])]
    assert record["hf_logprobs"] == pytest.approx(expected.tolist())
    assert record["positions"] == [1, 2]
    assert policy.training_during_forward is False
    assert policy.training is True


def test_hf_capture_rejects_cpu_lm_head(tmp_path):
    import torch

    base, adapter, _, _, _ = fixture(tmp_path)
    policy = torch.nn.Module()
    policy.lm_head = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA-resident tied LM head"):
        parity.write_hf_capture(policy, base=base, adapter=adapter,
                                input_ids=[0, 1], positions=[1], output=tmp_path / "capture.json")


def test_training_segment_capture_is_bounded_and_records_source():
    from types import SimpleNamespace

    long = SimpleNamespace(input_ids=tuple(range(200)), resum_segment_index=0)
    short = SimpleNamespace(input_ids=tuple(range(140)), resum_segment_index=2)
    rollouts = [SimpleNamespace(task_id="z", rollout_id="2", segments=[long]),
                SimpleNamespace(task_id="a", rollout_id="1", segments=[short])]
    ids, positions, source = parity.training_segment_capture(rollouts)
    assert ids == list(range(128))
    assert positions == [1, 2, 4, 8, 16, 32, 64, 127]
    assert source == {"task_id": "a", "rollout_id": "1", "resum_segment_index": 2,
                      "segment_tokens": 140, "captured_prefix_tokens": 128}


def test_capture_uses_verified_base_digest_without_hashing_base(tmp_path, monkeypatch):
    base, adapter, _, _, _ = fixture(tmp_path)
    digest = base_checkpoint_sha256(base)
    monkeypatch.setattr(parity, "base_checkpoint_sha256",
                        lambda path: pytest.fail("base checkpoint rehashed"))
    assert parity.provenance(base, adapter, known_base_sha256=digest)[
        "base_checkpoint_sha256"] == digest


def test_distributed_capture_forwards_on_nonwriter_rank(tmp_path, monkeypatch):
    import torch
    import torch.distributed as dist
    from types import SimpleNamespace

    class TinyPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = SimpleNamespace(weight=SimpleNamespace(device=torch.device("cuda:0")))
            self.config = SimpleNamespace(final_logit_softcapping=None)
            self.forwards = 0

        def forward(self, ids):
            self.forwards += 1
            return torch.zeros((1, len(ids[0]), 2), dtype=torch.bfloat16)

    policy = TinyPolicy()
    tensor = torch.tensor

    def cpu_tensor(data, *args, **kwargs):
        if kwargs.get("device") == torch.device("cuda:0"):
            kwargs["device"] = "cpu"
        return tensor(data, *args, **kwargs)

    monkeypatch.setattr(torch, "tensor", cpu_tensor)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 3)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda gathered, sample: gathered.__setitem__(slice(None), [sample] * 3))
    monkeypatch.setattr(dist, "broadcast_object_list", lambda status, src: None)
    monkeypatch.setattr(parity, "selected_logprobs", lambda *args, **kwargs: tensor([-1.]))
    monkeypatch.setattr(parity, "provenance", lambda *args, **kwargs:
                        pytest.fail("nonwriter rank checked files"))
    output = tmp_path / "hf_post_update_capture.json"
    parity.write_hf_capture(policy, base=tmp_path, adapter=tmp_path,
                            input_ids=[1, 2], positions=[1], output=output,
                            source={"task_id": "x"}, distributed=True)
    assert policy.forwards == 1
    assert not output.exists()


def test_post_update_capture_patch_applies_after_one_task_and_skip_zero(tmp_path):
    root = Path(__file__).resolve().parents[2]
    target = tmp_path / "benchmarks"
    target.mkdir()
    (target / "resum_training.py").write_bytes((root / "benchmarks/resum_training.py").read_bytes())
    for name in ("resum_train_step_one_task_diagnostic_candidate.patch",
                 "resum_train_step_skip_zero_advantage_candidate.patch",
                 "resum_post_update_hf_capture_candidate.patch"):
        subprocess.run(["patch", "-s", "-p1", "-d", str(tmp_path), "-i",
                        str(root / "benchmarks/patches" / name)], check=True)
    compiled = compile((target / "resum_training.py").read_text(), str(target), "exec")
    assert compiled is not None
    text = (target / "resum_training.py").read_text()
    assert text.index("verify_adapter_reload(policy, Path(args.output)") < text.index(
        "capture_ids, capture_positions, capture_source = training_segment_capture(rollouts)")
    assert "known_base_sha256=actual_base_sha256" in text
