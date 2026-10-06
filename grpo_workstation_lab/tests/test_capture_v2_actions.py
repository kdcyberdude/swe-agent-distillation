"""CPU checks for fail-closed APV2 chat action capture."""

import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from capture_v2_actions import (DEFAULT_MANIFEST, MANIFEST_SHA256, CASE_IDS,
                                chat_request, digest, parse_response, validate_manifest,
                                validate_server)


@pytest.fixture
def cases():
    return validate_manifest(DEFAULT_MANIFEST.read_bytes())


def response(case, generated):
    return {"model": "gemma-4-31b-it-qat-w4a16-ct",
            "prompt_token_ids": case["prompt_token_ids"],
            "choices": [{"index": 0, "token_ids": generated,
                         "finish_reason": "length",
                         "logprobs": {"content": [
                             {"token": f"token_id:{token}", "logprob": -1.25}
                             for token in generated]}}],
            "usage": {"prompt_tokens": len(case["prompt_token_ids"]),
                      "completion_tokens": len(generated)}}


def test_manifest_and_frozen_requests(cases):
    assert digest(DEFAULT_MANIFEST.read_bytes()) == MANIFEST_SHA256
    assert [case["case_id"] for case in cases] == list(CASE_IDS)
    first, long = map(chat_request, cases)
    assert first["messages"] == long["messages"]
    assert first["tools"] == long["tools"]
    assert first["seed"] == 202609281751 and first["max_tokens"] == 1024
    assert long["seed"] == 202609281753 and long["min_tokens"] == long["max_tokens"] == 128
    assert long["ignore_eos"] is True
    assert all(first[key] for key in ("logprobs", "return_token_ids", "return_tokens_as_token_ids", "include_reasoning"))


def test_manifest_bytes_must_be_exact():
    with pytest.raises(ValueError, match="SHA256"):
        validate_manifest(DEFAULT_MANIFEST.read_bytes() + b" ")


def test_response_keeps_all_action_ids_and_scores(cases):
    first = response(cases[0], [236820, 321, 236813])
    first["choices"][0]["finish_reason"] = "tool_calls"
    selected = parse_response(first, cases[0])
    assert selected["generated_token_ids"] == [236820, 321, 236813]
    assert selected["selected_raw_model_logprobs"] == [-1.25] * 3
    assert len(parse_response(response(cases[1], [42] * 128), cases[1])["generated_token_ids"]) == 128


@pytest.mark.parametrize("mutation", ["missing_id", "missing_score", "filtered_score", "wrong_prompt", "nan", "usage"])
def test_response_fails_closed(cases, mutation):
    item = response(cases[0], [236820, 321])
    item["choices"][0]["finish_reason"] = "stop"
    if mutation == "missing_id":
        item["choices"][0]["token_ids"] = None
    elif mutation == "missing_score":
        item["choices"][0]["logprobs"] = None
    elif mutation == "filtered_score":
        item["choices"][0]["logprobs"]["content"].pop()
    elif mutation == "wrong_prompt":
        item["prompt_token_ids"] = item["prompt_token_ids"][:-1]
    elif mutation == "nan":
        item["choices"][0]["logprobs"]["content"][0]["logprob"] = float("nan")
    else:
        item["usage"]["completion_tokens"] = 1
    with pytest.raises(ValueError):
        parse_response(item, cases[0])


def test_long_must_reach_exact_cap(cases):
    with pytest.raises(ValueError, match="frozen limits"):
        parse_response(response(cases[1], [42] * 127), cases[1])


def test_first_must_finish_naturally(cases):
    with pytest.raises(ValueError, match="naturally"):
        parse_response(response(cases[0], [42] * 1024), cases[0])


def test_server_config_requires_raw_base_and_loopback():
    config = json.loads((Path(__file__).resolve().parents[1] /
                         "experiments/APV2SERVE0/server_config.json").read_text())
    validate_server(json.dumps(config).encode(), "http://127.0.0.1:8021/v1", 3)
    altered = copy.deepcopy(config)
    altered["argv"] += ["--lora-modules", "adapter=/tmp/example"]
    with pytest.raises(ValueError, match="base policy"):
        validate_server(json.dumps(altered).encode(), "http://127.0.0.1:8021/v1", 3)
    with pytest.raises(ValueError, match="loopback"):
        validate_server(json.dumps(config).encode(), "http://example.com:8021/v1", 3)
