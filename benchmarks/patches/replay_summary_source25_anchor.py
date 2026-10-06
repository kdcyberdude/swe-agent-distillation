"""Replay archived source_end=25 with explicit failed-tool evidence in the summary prompt."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from replay_summary_source25 import DIAGNOSTIC, SOURCE, build_request, post_json, sha256


FAILURE_LIMIT = 3


def failed_command_anchors() -> tuple[list[dict], str]:
    trajectory_bytes = (SOURCE / "trajectory.json").read_bytes()
    messages = json.loads(trajectory_bytes)["messages"]
    commands: dict[str, str] = {}
    failures = []
    for message in messages[2:25]:
        if message["role"] == "assistant":
            for call in message.get("tool_calls") or []:
                try:
                    command = json.loads(call["function"]["arguments"])["command"]
                except (KeyError, json.JSONDecodeError):
                    continue
                commands[call["id"]] = command
        elif message["role"] == "tool":
            match = re.search(r"<returncode>(-?\d+)</returncode>", str(message.get("content", "")))
            if match is None or int(match.group(1)) == 0:
                continue
            command = commands.get(message.get("tool_call_id"))
            if not command:
                continue
            output = re.sub(r"</?(?:output|warning|returncode)>", "", message["content"])
            lines = [line.strip() for line in output.splitlines() if line.strip()]
            failures.append({"command_head": command.splitlines()[0][:160],
                             "command_sha256": sha256(command.encode()),
                             "exit_code": int(match.group(1)),
                             "error_tail": " | ".join(lines[-2:])[-350:]})
    return failures[-FAILURE_LIMIT:], sha256(trajectory_bytes)


def anchored_request() -> tuple[dict, dict]:
    body, evidence = build_request()
    failures, trajectory_sha = failed_command_anchors()
    if not failures:
        raise ValueError("No nonzero tool result found before source_end=25")
    rows = ["Observed failed commands from tool results:"]
    for item in failures:
        rows.append(f"- bash command: {item['command_head']} "
                    f"[command SHA256 {item['command_sha256']}]; "
                    f"exit code {item['exit_code']}; error tail: {item['error_tail']}")
    rows.append("State whether later syntax checks or tests verified that each failure was "
                "resolved. If none did, explicitly mark the affected edit unverified and "
                "potentially incomplete.")
    block = "\n\n" + "\n".join(rows)
    body["messages"][-1]["content"] += block
    evidence["anchor_block"] = block
    evidence["anchors"] = failures
    evidence["source_trajectory_sha256"] = trajectory_sha
    return body, evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if target == SOURCE.resolve() or DIAGNOSTIC.resolve() in target.parents:
        parser.error("Output directory must be outside the source diagnostic")
    body, evidence = anchored_request()
    evidence["experiment_id"] = "resum-native32k-summary-source25-anchor-v1"
    target.mkdir(parents=True, exist_ok=False)
    request_bytes = (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode()
    (target / "request.json").write_bytes(request_bytes)
    evidence["request_sha256"] = sha256(request_bytes)
    evidence["script_sha256"] = sha256(Path(__file__).read_bytes())
    server_root = args.base_url.rstrip("/")
    if server_root.endswith("/v1"):
        server_root = server_root[:-3]
    tokenize_body = {"model": body["model"], "messages": body["messages"],
                     "chat_template_kwargs": body["chat_template_kwargs"]}
    try:
        tokenize_bytes = post_json(server_root + "/tokenize", tokenize_body)
        (target / "tokenize_response.json").write_bytes(tokenize_bytes)
        count = int(json.loads(tokenize_bytes)["count"])
        evidence["replay_input_tokens"] = count
        evidence["tokenize_response_sha256"] = sha256(tokenize_bytes)
        if count + body["max_tokens"] > 32768 - 256:
            raise RuntimeError("Replay exceeds native-32k context reservation")
        response_bytes = post_json(server_root + "/v1/chat/completions", body)
        (target / "response.json").write_bytes(response_bytes)
        response = json.loads(response_bytes)
        evidence["response_sha256"] = sha256(response_bytes)
        evidence["finish_reason"] = response["choices"][0]["finish_reason"]
        evidence["usage"] = response.get("usage")
        evidence["replay_summary"] = response["choices"][0]["message"].get("content")
    except Exception as error:
        evidence["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (target / "evidence.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    print(target / "evidence.json")


if __name__ == "__main__":
    main()
