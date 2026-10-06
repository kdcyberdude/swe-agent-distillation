"""CPU-only checks for the fresh FIRST actor's exact score receipt."""

import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import one_call_cached_actor as actor

CAPTURE = LAB / "experiments/APV3FIRST5090ZERO0/capture"


def saved_response():
    response = json.loads((CAPTURE / "action.response.body").read_bytes())
    response["sampling_selected_logprobs"] = [
        row["logprob"] for row in response["choices"][0]["logprobs"]["content"]]
    return response


def test_saved_first_response_exact_raw_ids_and_scores():
    response = saved_response()
    rows = actor.response_rows(response, response["prompt_token_ids"])
    choice = response["choices"][0]
    assert len(rows["prompt_token_ids"]) == 1302
    assert len(rows["generated_token_ids"]) == 183
    assert rows["generated_token_ids"] == choice["token_ids"]
    assert rows["selected_raw_model_logprobs"] == [
        item["logprob"] for item in choice["logprobs"]["content"]]
    assert rows["finish_reason"] == "tool_calls"


def test_score_receipt_rejects_alignment_and_incomplete_action():
    response = saved_response()
    prompt = response["prompt_token_ids"]
    response["choices"][0]["logprobs"]["content"][0]["token"] = "token_id:0"
    with pytest.raises(ValueError, match="does not align"):
        actor.response_rows(response, prompt)
    response = saved_response()
    response["choices"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="complete response"):
        actor.response_rows(response, prompt)
    response = saved_response()
    response["sampling_selected_logprobs"] = [0.0]
    with pytest.raises(ValueError, match="complete response"):
        actor.response_rows(response, prompt)


def test_only_cached_localhost_endpoint():
    actor.valid_base_url("http://127.0.0.1:8023/v1")
    for url in ("http://127.0.0.1:8024/v1", "http://example.com:8023/v1",
                "https://127.0.0.1:8023/v1", "http://127.0.0.1:8023/v1/other"):
        with pytest.raises(ValueError, match="only the cached"):
            actor.valid_base_url(url)


def test_default_agent_one_call_parser_and_tool_receipt(tmp_path, monkeypatch):
    """Exercise installed LiteLLM and mini-swe-agent without Docker or GPU."""
    from threading import Thread
    import same_engine_server as bridge
    from transformers import AutoTokenizer
    sys.path.insert(0, str(actor.MINI))
    from minisweagent.environments.docker import DockerEnvironment

    case = bridge.frozen()
    old = saved_response()["choices"][0]
    ids = old["token_ids"]
    scores = [row["logprob"] for row in old["logprobs"]["content"]]
    tokenizer = AutoTokenizer.from_pretrained(bridge.BASE, local_files_only=True)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    (tmp_path / "worker_identity.json").write_text("{}\n")
    server = bridge.OneCallServer(("127.0.0.1", 0), case,
        lambda _: (ids, scores, scores, decoded), tmp_path)
    server.tokenized = True
    server.timeout = 10
    thread = Thread(target=server.handle_request, daemon=True)
    thread.start()
    monkeypatch.setattr(DockerEnvironment, "execute",
                        lambda self, action, *a, **kw: {
                            "output": "found source", "returncode": 0, "exception_info": ""})
    observed = json.loads((CAPTURE / "observed_first_query.json").read_text())
    observed["model_kwargs"]["api_base"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
    args = type("Args", (), {"output_dir": tmp_path,
            "base_url": observed["model_kwargs"]["api_base"], "timeout": 10})()
    reset = {"docker_arguments": [], "container_id": "borrowed-test-container"}
    (tmp_path / "empty_mini_config").mkdir()  # observer created it first
    try:
        result = actor.actor_step(args, reset, observed)
    finally:
        thread.join(timeout=12)
        server.server_close()
    assert result["n_calls"] == 1
    assert len(result["parser"]["actions"]) == 1
    assert result["tool_result"]["output"]["output"] == "found source"
    assert (tmp_path / "chat.request.body").is_file()
    assert (tmp_path / "chat.response.body").is_file()
    response = json.loads((tmp_path / "chat.response.body").read_text())
    rows = actor.response_rows(response, case["ids"])
    link = actor.link_actor_result(result, response, rows)
    assert link["response_id"] == response["id"]
    assert link["tool_call_id"] == response["choices"][0]["message"]["tool_calls"][0]["id"]
    from copy import deepcopy
    stale = deepcopy(response)
    stale["id"] = "stale-response"
    with pytest.raises(ValueError, match="response identity"):
        actor.link_actor_result(result, stale, rows)
    stale = deepcopy(response)
    stale["choices"][0]["message"]["tool_calls"][0]["id"] = "stale-tool"
    with pytest.raises(ValueError, match="parsed message or tool call"):
        actor.link_actor_result(result, stale, rows)
    stale = deepcopy(response)
    stale["choices"][0]["logprobs"]["content"][0]["logprob"] -= 1
    with pytest.raises(ValueError, match="raw selected scores"):
        actor.link_actor_result(result, stale, rows)
    wrong_action = deepcopy(result)
    wrong_action["tool_result"]["executed_action"] = {"command": "different"}
    with pytest.raises(ValueError, match="executed bash action"):
        actor.link_actor_result(wrong_action, response, rows)


def test_docker_timeout_is_failure_and_preserves_tool_attempt(tmp_path, monkeypatch):
    from threading import Thread
    import same_engine_server as bridge
    from transformers import AutoTokenizer
    sys.path.insert(0, str(actor.MINI))
    from minisweagent.environments.docker import DockerEnvironment

    case = bridge.frozen()
    choice = saved_response()["choices"][0]
    ids = choice["token_ids"]
    scores = [row["logprob"] for row in choice["logprobs"]["content"]]
    decoded = AutoTokenizer.from_pretrained(bridge.BASE, local_files_only=True).decode(
        ids, skip_special_tokens=False)
    (tmp_path / "worker_identity.json").write_text("{}\n")
    server = bridge.OneCallServer(("127.0.0.1", 0), case,
        lambda _: (ids, scores, scores, decoded), tmp_path)
    server.tokenized = True
    server.timeout = 10
    thread = Thread(target=server.handle_request, daemon=True)
    thread.start()
    instances = []
    def timed_out(self, action, *a, **kw):
        instances.append(self)
        return {"output": "partial", "returncode": -1,
                "exception_info": "An error occurred while executing the command: timed out"}
    monkeypatch.setattr(DockerEnvironment, "execute", timed_out)
    observed = json.loads((CAPTURE / "observed_first_query.json").read_text())
    observed["model_kwargs"]["api_base"] = f"http://127.0.0.1:{server.server_address[1]}/v1"
    args = type("Args", (), {"output_dir": tmp_path,
            "base_url": observed["model_kwargs"]["api_base"], "timeout": 10})()
    reset = {"docker_arguments": [], "container_id": "borrowed-test-container"}
    try:
        with pytest.raises(ValueError, match="Docker tool execution failed or timed out"):
            actor.actor_step(args, reset, observed)
    finally:
        thread.join(timeout=12)
        server.server_close()
    attempt = json.loads((tmp_path / "tool_attempt.json").read_text())
    assert attempt["output"]["returncode"] == -1
    assert attempt["status"] == "attempted"
    assert instances[0].container_id is None
    assert not (tmp_path / "agent_trajectory.json").exists()


def test_live_worker_identity_schema_selects_local_rank_zero_without_request():
    path = LAB / "experiments/SAMEENGCACHESERVE0/capture/worker_identity.json"
    workers = json.loads(path.read_text())["ranks"]
    assert [row["local_rank"] for row in workers] == list(range(6))
    assert all("rank" not in row for row in workers)
    assert actor.rank_zero_pid(workers) == workers[0]["pid"]
    duplicate = [dict(row) for row in workers]
    duplicate[1]["local_rank"] = 0
    with pytest.raises(ValueError, match="local ranks"):
        actor.rank_zero_pid(duplicate)


def test_guarded_action1_continuation_reuses_exact_tokenize_without_http(monkeypatch):
    prior = LAB / "experiments/SAMEENGFIRSTACTION1/capture"
    command = json.loads((prior / "command.json").read_text())
    argv = command["argv"]
    argument = lambda flag: argv[argv.index(flag) + 1]
    first = json.loads(actor.FIRST.read_text())
    reused = actor.reuse_tokenize(
        prior, LAB / "experiments/SAMEENGCACHESERVE0/capture",
        command["reset_receipt_sha256"], command["holder_before"],
        command["bridge_before"], command["server_manifest_sha256"], first,
        Path(argument("--reset-receipt")), argument("--holder-unit"),
        argument("--base-url"))
    monkeypatch.setattr(actor, "post", lambda *a, **kw: pytest.fail("second tokenize HTTP"))
    assert actor.acquire_tokenize(reused[0], reused, argument("--base-url"), 1) == reused[1]
    with pytest.raises(ValueError, match="fresh observed tokenize request differs"):
        actor.acquire_tokenize(b"different", reused, argument("--base-url"), 1)


def test_guarded_continuation_rejects_prior_chat_or_changed_tokenize(tmp_path, monkeypatch):
    import shutil
    source = LAB / "experiments/SAMEENGFIRSTACTION1/capture"
    prior = tmp_path / "experiments/SAMEENGFIRSTACTION1/capture"
    prior.parent.mkdir(parents=True)
    shutil.copytree(source, prior)
    shutil.copy(source.parent / "unit.log", prior.parent / "unit.log")
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    source_bridge = LAB / "experiments/SAMEENGCACHESERVE0/capture"
    for name in ("tokenize.request.body", "tokenize.response.body", "pre_action.json"):
        shutil.copy(source_bridge / name, bridge / name)
    monkeypatch.setattr(actor, "LAB", tmp_path)
    command = json.loads((prior / "command.json").read_text())
    argv = command["argv"]
    argv[argv.index("--bridge-capture-dir") + 1] = str(bridge)
    (prior / "command.json").write_text(json.dumps(command))
    argument = lambda flag: argv[argv.index(flag) + 1]
    first = json.loads(actor.FIRST.read_text())
    def checked():
        return actor.reuse_tokenize(prior, bridge, command["reset_receipt_sha256"],
            command["holder_before"], command["bridge_before"],
            command["server_manifest_sha256"], first,
            Path(argument("--reset-receipt")), argument("--holder-unit"),
            argument("--base-url"))
    assert len(checked()[1]) == 8227
    (bridge / "chat.request.body").write_bytes(b"old chat")
    with pytest.raises(ValueError, match="chat, generation, or tool"):
        checked()
    (bridge / "chat.request.body").unlink()
    (bridge / "tokenize.response.body").write_bytes(b"changed")
    with pytest.raises(ValueError, match="tokenize bytes differ"):
        checked()


def test_fresh_v1_actor_selects_versioned_bridge_and_tokenizes_once(monkeypatch):
    import one_call_cached_actor_v1 as v1
    old_manifest, old_id = actor.SERVER_MANIFEST, actor.BRIDGE_ID
    try:
        v1.configure()
        assert actor.BRIDGE_ID == "SAMEENGCACHESERVE1"
        manifest = json.loads(actor.SERVER_MANIFEST.read_text())
        assert actor.bridge_unit(manifest) == "grpo-lab-sameengcacheserve1.service"
        assert manifest["resource_request"]["artifact_root"].endswith("SAMEENGCACHESERVE1")
        calls = []
        def fake_post(url, body, timeout):
            calls.append((url, body, timeout))
            return 200, b'{"tokens": [1]}'
        monkeypatch.setattr(actor, "post", fake_post)
        assert actor.acquire_tokenize(b"first", None,
            "http://127.0.0.1:8023/v1", 30) == b'{"tokens": [1]}'
        assert calls == [("http://127.0.0.1:8023/tokenize", b"first", 30)]
    finally:
        actor.SERVER_MANIFEST, actor.BRIDGE_ID = old_manifest, old_id
