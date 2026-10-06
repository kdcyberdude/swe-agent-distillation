"""One frozen #5 FIRST chat request to an already-tokenized cached bridge.

No Docker, agent tool execution, retry, or optimizer admission. The parent owns
service/lease launch and the only live request authorization.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import one_call_cached_actor as actor
import same_engine_server as bridge
from capture_v2_actions import post, save, save_json

LAB = actor.LAB
PRIOR = LAB / "experiments/APV3FIRST5090ZERO0/capture/action.request.body"
PRIOR_SHA256 = "a254863710f1acd276d60d715bff8198a1ba315ce22ae00951ff2e0d061f8dcf"
SERVER_MANIFEST = actor.SERVER_MANIFEST


def require(ok: bool, message: str) -> None:
    actor.require(ok, message)


def preflight(capture_dir: Path, base_url: str, output_dir: Path) -> tuple[bytes, dict, dict, dict]:
    actor.valid_base_url(base_url)
    require(not output_dir.exists(), "direct capture output must be new")
    request = PRIOR.read_bytes()
    require(actor.sha(request) == PRIOR_SHA256, "frozen old FIRST chat body changed")
    case = bridge.frozen()
    bridge.validate_chat(json.loads(request), case)
    manifest_raw = SERVER_MANIFEST.read_bytes()
    manifest = json.loads(manifest_raw)
    require(manifest.get("id") == "SAMEENGCACHESERVE0" and
            manifest.get("frozen_first_input_sha256") == bridge.INPUT_SHA and
            manifest.get("policy_condition") == "zero_adapter" and
            manifest.get("maximum_generated_tokens") == 256 and
            manifest.get("qualified_for_optimizer") is False,
            "cached bridge manifest differs")
    identity = actor.bridge_identity(capture_dir, manifest)
    pre_action = json.loads((capture_dir / "pre_action.json").read_text())
    require(pre_action.get("input_manifest_sha256") == bridge.INPUT_SHA and
            pre_action.get("server_manifest_sha256") == actor.sha(manifest_raw) and
            pre_action.get("prompt_token_ids") == case["ids"] and
            pre_action.get("messages") == case["messages"] and
            pre_action.get("tools") == case["tools"],
            "bridge pre-action differs")
    tokenize_request = json.loads((capture_dir / "tokenize.request.body").read_bytes())
    tokenize_response = json.loads((capture_dir / "tokenize.response.body").read_bytes())
    require(bridge.validate_tokenize(tokenize_request, case) == case["ids"] and
            tokenize_response.get("tokens") == case["ids"] and
            tokenize_response.get("count") == len(case["ids"]) and
            tokenize_response.get("max_model_len", 0) >= len(case["ids"]) + 1024,
            "live bridge's one tokenize exchange differs")
    for name in ("chat.request.body", "chat.response.body", "call_freeze.json",
                 "generation_trace.json", "chat.trace.json", "rank_scores.json",
                 "rank_comparison.json"):
        require(not (capture_dir / name).exists(),
                "bridge already has a chat/generation attempt")
    return request, case, manifest, identity


def validate_bridge_result(capture_dir: Path, request: bytes, response: bytes,
                           case: dict, manifest: dict, identity: dict) -> dict:
    parsed = json.loads(response)
    rows = actor.response_rows(parsed, case["ids"])
    require((capture_dir / "chat.request.body").read_bytes() == request and
            (capture_dir / "chat.response.body").read_bytes() == response,
            "raw response or request differs from bridge bytes")
    call_freeze = json.loads((capture_dir / "call_freeze.json").read_text())
    trace = json.loads((capture_dir / "generation_trace.json").read_text())
    chat_trace = json.loads((capture_dir / "chat.trace.json").read_text())
    comparison = json.loads((capture_dir / "rank_comparison.json").read_text())
    require(call_freeze.get("request_sha256") == actor.sha(request) and
            call_freeze.get("input_manifest_sha256") == bridge.INPUT_SHA and
            call_freeze.get("server_manifest_sha256") == actor.sha(SERVER_MANIFEST.read_bytes()) and
            call_freeze.get("worker_identity_sha256") == identity["worker_identity_sha256"] and
            trace.get("generated_token_ids") == rows["generated_token_ids"] and
            trace.get("raw_model_logprobs") == rows["selected_raw_model_logprobs"] and
            trace.get("sampling_distribution_logprobs") ==
            rows["selected_sampling_distribution_logprobs"] and
            chat_trace.get("response") == parsed and
            comparison.get("all_six_within_limits") is True,
            "bridge freeze, trace, or six-rank gate differs")
    call = parsed["choices"][0]["message"].get("tool_calls")
    require(isinstance(call, list) and len(call) == 1 and
            call[0].get("type") == "function" and
            call[0].get("function", {}).get("name") == "bash" and
            isinstance(call[0].get("id"), str) and call[0]["id"] and
            isinstance(json.loads(call[0]["function"]["arguments"]).get("command"), str) and
            json.loads(call[0]["function"]["arguments"])["command"].strip(),
            "complete bash tool call missing")
    return {"action": rows, "tool_call": call[0],
            "bridge_call_freeze_sha256": actor.v3.sha(capture_dir / "call_freeze.json"),
            "bridge_generation_trace_sha256": actor.v3.sha(capture_dir / "generation_trace.json"),
            "bridge_rank_comparison_sha256": actor.v3.sha(capture_dir / "rank_comparison.json")}


def run(args: argparse.Namespace) -> Path:
    require(0 < args.timeout <= 600, "direct call timeout must be 1..600 seconds")
    request, case, manifest, identity = preflight(args.bridge_capture_dir,
                                                  args.base_url, args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save_json(args.output_dir / "command.json", {"argv": sys.argv,
              "bridge_identity": identity,
              "server_manifest_sha256": actor.v3.sha(SERVER_MANIFEST),
              "frozen_request_sha256": PRIOR_SHA256})
    stage = "freeze"
    try:
        save(args.output_dir / "chat.request.body", request)
        save_json(args.output_dir / "input_freeze.json", {
            "status": "frozen_before_own_sampling", "case_id": actor.v3.CASE_ID,
            "input_manifest_sha256": bridge.INPUT_SHA,
            "server_manifest_sha256": actor.v3.sha(SERVER_MANIFEST),
            "worker_identity": identity, "request_body_sha256": actor.sha(request),
            "prompt_token_ids": case["ids"],
            "tokenize_request_sha256": actor.v3.sha(args.bridge_capture_dir / "tokenize.request.body"),
            "tokenize_response_sha256": actor.v3.sha(args.bridge_capture_dir / "tokenize.response.body")})
        require(actor.bridge_identity(args.bridge_capture_dir, manifest) == identity,
                "bridge changed after freeze")
        stage = "chat"
        status, raw = post(args.base_url + "/chat/completions", request, args.timeout)
        save(args.output_dir / "chat.response.body", raw)
        require(status == 200, "one direct chat did not return HTTP 200")
        stage = "validate"
        checked = validate_bridge_result(args.bridge_capture_dir, request, raw,
                                         case, manifest, identity)
        result = {"schema_version": 1, "status": "one_direct_chat_captured",
                  "case_id": actor.v3.CASE_ID,
                  "input_freeze_sha256": actor.v3.sha(args.output_dir / "input_freeze.json"),
                  "request_body_sha256": actor.sha(request),
                  "response_body_sha256": actor.sha(raw),
                  "bridge_identity": identity, **checked,
                  "docker_actions": 0, "qualified_for_optimizer": False,
                  "long_context_qualified": False}
        save_json(args.output_dir / "direct_capture.json", result)
        return args.output_dir / "direct_capture.json"
    except BaseException as error:
        save_json(args.output_dir / "failure.json", {"status": "failed", "stage": stage,
                  "error_type": type(error).__name__, "message": str(error),
                  "chat_may_have_started": stage in ("chat", "validate")})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-capture-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8023/v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=600)
    path = run(parser.parse_args())
    print(actor.v3.sha(path), path, flush=True)


if __name__ == "__main__":
    main()
