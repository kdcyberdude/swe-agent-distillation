"""CPU-only one-call bridge protocol and exact frozen fixture tests."""

import json
from pathlib import Path
import sys
from threading import Thread
from urllib.request import Request, urlopen

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import same_engine_server as bridge

CAPTURE = LAB / "experiments/APV3FIRST5090ZERO0/capture"


def fixture_data():
    case = bridge.frozen()
    response = json.loads((CAPTURE / "action.response.body").read_text())
    selected = response["choices"][0]
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(bridge.BASE, local_files_only=True)
    decoded = tokenizer.decode(selected["token_ids"], skip_special_tokens=False)
    return case, selected, decoded


def test_exact_first_tokenize_only_and_local_diagnostic():
    case, _, _ = fixture_data()
    original = json.loads((CAPTURE / "tokenize.request.body").read_text())
    assert bridge.validate_tokenize(original, case) == case["ids"]
    changed = dict(original, messages=[{"role": "user", "content": "other task"}])
    with pytest.raises(ValueError, match="only the observed first"):
        bridge.validate_tokenize(changed, case)
    diagnostic = bridge.local_tokenization_diagnostic(case)
    assert diagnostic["frozen_token_count"] == 1302
    assert diagnostic["local_token_count"] == 1301
    assert diagnostic["first_difference"] == 23
    assert diagnostic["exact_match"] is False


def test_exact_chat_controls_and_strict_original_tool_protocol():
    case, selected, decoded = fixture_data()
    request = json.loads((CAPTURE / "action.request.body").read_text())
    bridge.validate_chat(request, case)
    changed = dict(request, seed=1)
    with pytest.raises(ValueError, match="neutral controls differ"):
        bridge.validate_chat(changed, case)
    for key, value in (("min_tokens", 1), ("truncate_prompt_tokens", 100),
                       ("include_reasoning", False),
                       ("skip_special_tokens", True),
                       ("spaces_between_special_tokens", False),
                       ("top_logprobs", 2), ("tool_choice", "none"),
                       ("timeout", 10)):
        with pytest.raises(ValueError, match="neutral controls differ"):
            bridge.validate_chat(dict(request, **{key: value}), case)
    changed = dict(request, arbitrary_override=True)
    with pytest.raises(ValueError, match="neutral controls differ"):
        bridge.validate_chat(changed, case)
    reasoning, command = bridge.parse_bash_action(decoded)
    assert reasoning.startswith("The user wants to fix a bug")
    assert command.startswith('grep -r "get_parameterless_sub_dependant"')
    with pytest.raises(ValueError, match="complete original"):
        bridge.parse_bash_action(decoded[:-16])


def test_response_has_exact_ids_raw_scores_and_bash_call():
    case, selected, decoded = fixture_data()
    ids = selected["token_ids"]
    raw = [item["logprob"] for item in selected["logprobs"]["content"]]
    output = bridge.format_chat_response(case["ids"], ids, raw, list(raw),
                                         decoded, "a" * 64)
    choice = output["choices"][0]
    assert output["prompt_token_ids"] == case["ids"]
    assert choice["token_ids"] == ids
    assert choice["finish_reason"] == "tool_calls"
    assert [item["logprob"] for item in choice["logprobs"]["content"]] == raw
    assert output["sampling_selected_logprobs"] == raw
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"])["command"]
    with pytest.raises(ValueError, match="complete original"):
        bridge.format_chat_response(case["ids"], ids, raw, raw, decoded[:-16], "a" * 64)


def test_local_http_one_call_trace_and_no_second_action(tmp_path):
    case, selected, decoded = fixture_data()
    ids = selected["token_ids"]
    raw = [item["logprob"] for item in selected["logprobs"]["content"]]
    seen = []
    def fake_generate(prompt):
        seen.append(prompt)
        return ids, raw, list(raw), decoded
    (tmp_path / "worker_identity.json").write_text("{}\n")
    server = bridge.OneCallServer(("127.0.0.1", 0), case, fake_generate, tmp_path)
    server.timeout = 5
    thread = Thread(target=lambda: (server.handle_request(), server.handle_request(),
                                    server.handle_request()), daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    def post(path, body):
        request = Request(url + path, json.dumps(body).encode(),
                          {"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            return json.load(response)
    token_request = json.loads((CAPTURE / "tokenize.request.body").read_text())
    tokenized = post("/tokenize", token_request)
    assert tokenized["tokens"] == case["ids"]
    chat_request = json.loads((CAPTURE / "action.request.body").read_text())
    chat = post("/v1/chat/completions", chat_request)
    assert chat["choices"][0]["token_ids"] == ids
    assert seen == [case["ids"]]
    from urllib.error import HTTPError
    with pytest.raises(HTTPError) as error:
        post("/v1/chat/completions", chat_request)
    assert error.value.code == 400
    thread.join(timeout=6)
    server.server_close()
    assert json.loads((tmp_path / "chat.trace.json").read_text())[
        "raw_model_logprobs"] == raw
    assert (tmp_path / "chat.request.body").is_file()
    assert (tmp_path / "chat.response.body").is_file()


def test_code_pins_are_current():
    row = bridge.validate_code_pins()
    assert row["maximum_generated_tokens"] == bridge.MAX_OUTPUT


def test_rank0_behavior_score_gate_preserves_all_rank_rows():
    rows = [{"rank": rank, "ids": [7, 8], "raw": [-1.0, -2.0]}
            for rank in range(6)]
    assert bridge.rank_behavior_comparison(rows)["all_six_within_limits"]
    rows[4]["raw"] = [-1.2, -2.2]
    result = bridge.rank_behavior_comparison(rows)
    assert not result["all_six_within_limits"]
    assert not result["per_rank"][4]["within_limits"]


def test_actual_litellm_client_parses_mocked_tool_response(tmp_path):
    import litellm
    case, selected, decoded = fixture_data()
    ids = selected["token_ids"]
    raw = [item["logprob"] for item in selected["logprobs"]["content"]]
    (tmp_path / "worker_identity.json").write_text("{}\n")
    server = bridge.OneCallServer(("127.0.0.1", 0), case,
        lambda _: (ids, raw, list(raw), decoded), tmp_path)
    server.timeout = 10
    thread = Thread(target=lambda: (server.handle_request(), server.handle_request()),
                    daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    token_request = Request(base + "/tokenize", json.dumps({
        "model": bridge.MODEL, "messages": case["messages"],
        "tools": case["tools"]}).encode(), {"Content-Type": "application/json"})
    with urlopen(token_request, timeout=5) as response:
        assert json.load(response)["tokens"] == case["ids"]
    response = litellm.completion(
        model="hosted_vllm/" + bridge.MODEL, api_base=base + "/v1",
        messages=case["messages"], tools=case["tools"],
        temperature=1, top_p=1, seed=bridge.SEED, max_tokens=1024,
        logprobs=True, top_logprobs=0, parallel_tool_calls=True,
        extra_body={"return_token_ids": True,
                    "return_tokens_as_token_ids": True, "top_k": 0},
        drop_params=True, timeout=30)
    assert response.choices[0].message.tool_calls[0].function.name == "bash"
    assert len(response.choices[0].logprobs.content) == 183
    parsed = response.model_dump(mode="json")
    assert parsed.get("prompt_token_ids") == case["ids"]
    choice = parsed["choices"][0]
    assert choice.get("token_ids", (choice.get("provider_specific_fields") or {}).get(
        "token_ids")) == ids
    sys.path.insert(0, str(bridge.ROOT / "benchmarks/vendor/mini-swe-agent/src"))
    from minisweagent.models.utils.actions_toolcall import parse_toolcall_actions
    actions = parse_toolcall_actions(response.choices[0].message.tool_calls,
                                     format_error_template="{{ error }}")
    assert actions[0]["command"].startswith('grep -r "get_parameterless_sub_dependant"')
    thread.join(timeout=12)
    server.server_close()
