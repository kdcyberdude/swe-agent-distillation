"""CPU-only direct chat capture checks; never contact port 8023."""

import json
from pathlib import Path
import sys

import pytest

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import one_call_cached_direct as direct


def test_frozen_first_request_and_preflight_without_http(tmp_path, monkeypatch):
    source = LAB / "experiments/SAMEENGCACHESERVE0/capture"
    for name in ("pre_action.json", "tokenize.request.body", "tokenize.response.body"):
        (tmp_path / name).write_bytes((source / name).read_bytes())
    identity = {"worker_identity_sha256": "worker-pin"}
    monkeypatch.setattr(direct.actor, "bridge_identity", lambda *a: identity)
    monkeypatch.setattr(direct, "post", lambda *a: pytest.fail("unexpected HTTP"))
    request, case, manifest, seen = direct.preflight(
        tmp_path, "http://127.0.0.1:8023/v1", tmp_path / "new")
    assert direct.actor.sha(request) == direct.PRIOR_SHA256
    assert len(case["ids"]) == 1302 and seen == identity
    assert manifest["id"] == "SAMEENGCACHESERVE0"
    (tmp_path / "call_freeze.json").write_text("{}")
    with pytest.raises(ValueError, match="already has a chat"):
        direct.preflight(tmp_path, "http://127.0.0.1:8023/v1", tmp_path / "new")


def test_complete_raw_scores_and_six_rank_trace_link(tmp_path):
    from transformers import AutoTokenizer
    case = direct.bridge.frozen()
    old = json.loads((LAB / "experiments/APV3FIRST5090ZERO0/capture/action.response.body").read_text())
    choice = old["choices"][0]
    ids = choice["token_ids"]
    scores = [row["logprob"] for row in choice["logprobs"]["content"]]
    decoded = AutoTokenizer.from_pretrained(direct.bridge.BASE, local_files_only=True).decode(
        ids, skip_special_tokens=False)
    request = direct.PRIOR.read_bytes()
    response = direct.bridge.format_chat_response(case["ids"], ids, scores,
        scores, decoded, direct.actor.sha(request))
    raw = json.dumps(response).encode()
    identity = {"worker_identity_sha256": "worker-pin"}
    files = {
        "chat.request.body": request,
        "chat.response.body": raw,
        "call_freeze.json": {"request_sha256": direct.actor.sha(request),
            "input_manifest_sha256": direct.bridge.INPUT_SHA,
            "server_manifest_sha256": direct.actor.v3.sha(direct.SERVER_MANIFEST),
            "worker_identity_sha256": "worker-pin"},
        "generation_trace.json": {"generated_token_ids": ids,
            "raw_model_logprobs": scores, "sampling_distribution_logprobs": scores},
        "chat.trace.json": {"response": response},
        "rank_comparison.json": {"all_six_within_limits": True},
    }
    for name, content in files.items():
        (tmp_path / name).write_bytes(content if isinstance(content, bytes)
                                      else json.dumps(content).encode())
    checked = direct.validate_bridge_result(tmp_path, request, raw, case, {}, identity)
    assert checked["action"]["generated_token_ids"] == ids
    assert checked["tool_call"]["function"]["name"] == "bash"
    trace = json.loads((tmp_path / "generation_trace.json").read_text())
    trace["raw_model_logprobs"][0] -= 1
    (tmp_path / "generation_trace.json").write_text(json.dumps(trace))
    with pytest.raises(ValueError, match="trace"):
        direct.validate_bridge_result(tmp_path, request, raw, case, {}, identity)
