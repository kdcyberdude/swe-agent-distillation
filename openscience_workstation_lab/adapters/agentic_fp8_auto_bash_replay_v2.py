"""CPU replay of immutable AGENTICFP8AUTOBASH1 automatic-tool evidence."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / "openscience_workstation_lab/experiments/AGENTICFP8AUTOBASH1"
REQUEST_SHA256 = "ffa798e95957bbf10455083fbbbe76ab29f0241092f0fa8aa2244ab8467fc9fc"
RESPONSE_SHA256 = "0b3de20e1a153df955b1777445a6ef4c1f7d85ec15de33de098499ad47851ad8"
TOKENIZER_SHA256 = "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"


def validate(request: dict, response: dict, tokenizer: Tokenizer) -> dict:
    if (request.get("model") != "agentic-27b-fp8-channel" or
            request.get("tool_choice") != "auto" or request.get("max_tokens") != 512 or
            request.get("return_token_ids") is not True or
            len(request.get("tools") or []) != 1 or
            request["tools"][0].get("function", {}).get("name") != "bash"):
        raise ValueError("Saved request contract differs")
    choices = response.get("choices") or []
    if len(choices) != 1:
        raise ValueError("Expected exactly one choice")
    choice = choices[0]
    ids = choice.get("token_ids")
    usage = response.get("usage") or {}
    if (not isinstance(ids, list) or not ids or len(ids) > 512 or
            not all(type(token) is int and token >= 0 for token in ids) or
            usage.get("completion_tokens") != len(ids) or
            choice.get("finish_reason") != "tool_calls"):
        raise ValueError("Missing IDs, wrong usage, or wrong auto-tool finish")
    raw = tokenizer.decode(ids, skip_special_tokens=False)
    match = re.search(r"<tool_call>\s{0,32}<function=bash>\s{0,32}"
                      r"<parameter=command>\s{0,32}pwd\s{0,32}</parameter>\s{0,32}"
                      r"</function>\s{0,32}</tool_call>", raw)
    suffix = raw[match.end():] if match else ""
    calls = (choice.get("message") or {}).get("tool_calls") or []
    if (not match or re.search(r"\s{33,}", raw) or
            not re.fullmatch(r"\s{0,32}<\|im_end\|>\s{0,32}", suffix) or
            raw.count("<tool_call>") != 1 or raw.count("</tool_call>") != 1 or
            len(calls) != 1 or calls[0].get("type") != "function" or
            not isinstance(calls[0].get("id"), str) or not calls[0]["id"].strip() or
            calls[0].get("function", {}).get("name") != "bash"):
        raise ValueError("Raw and parsed tool calls differ or are incomplete")
    try:
        arguments = json.loads(calls[0]["function"].get("arguments", "null"))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed parsed arguments") from exc
    if arguments != {"command": "pwd"}:
        raise ValueError("Parsed command differs from raw command")
    return {"status": "auto_tool_protocol_pass", "finish_reason": "tool_calls",
            "completion_token_ids_count": len(ids), "tool": "bash", "command": "pwd"}


def replay() -> dict:
    request_bytes = (ARTIFACT / "tool_request.json").read_bytes()
    response_bytes = (ARTIFACT / "tool_response.json").read_bytes()
    tokenizer_path = ROOT / "models/agentic-27b/tokenizer.json"
    if (hashlib.sha256(request_bytes).hexdigest() != REQUEST_SHA256 or
            hashlib.sha256(response_bytes).hexdigest() != RESPONSE_SHA256 or
            hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != TOKENIZER_SHA256):
        raise ValueError("Immutable source bytes differ")
    old = json.loads((ARTIFACT / "probe_result.json").read_text())
    if (old.get("status") != "failed" or old.get("request_sha256") != REQUEST_SHA256 or
            old.get("response_sha256") != RESPONSE_SHA256):
        raise ValueError("Original failed wrapper receipt changed")
    result = validate(json.loads(request_bytes), json.loads(response_bytes),
                      Tokenizer.from_file(str(tokenizer_path)))
    result.update(request_sha256=REQUEST_SHA256, response_sha256=RESPONSE_SHA256,
                  original_wrapper_status="failed", original_wrapper_preserved=True)
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
