"""Bounded actual native CLI grep/glob diagnostic with a fake local model.

Reuse v11's bridge, Docker ownership and cleanup; no task, verifier or GPU.
"""

import json
import os
from pathlib import Path
import re
import shutil
import sys

import native_cli_fake_v11 as prior

sys.path.insert(0, str(prior.LAB / "adapters"))
import offline_search_helper_v1 as helper

PROPOSAL = prior.LAB / "configs/native_offline_search_v1_proposal.json"
_prepare = prior.prepare
_snapshot = prior.snapshot_sources
_build = prior.build_container_command
_inspect = prior.validate_inspect
_bash = prior.require_completed_bash
_gate = prior.source_gate


class SearchProvider(prior.FakeProvider):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        names = [x.get("function", {}).get("name") for x in body.get("tools", [])]
        results = [x for x in body.get("messages", []) if x.get("role") == "tool"]
        offer = all(x in names for x in ("grep", "glob", "bash")) and not results
        self.seen.append({"method": "POST", "path": self.path, "model": body.get("model"),
                          "tool_names": names, "has_tool_result": bool(results),
                          "emitted_tool": offer, "tool_results": results})
        message = {"role": "assistant", "content": "Offline search diagnostic completed."}
        if offer:
            calls = [("grep", {"pattern": "offline_search_sentinel", "include": "*.txt"}),
                     ("glob", {"pattern": "fixture-search.txt"}),
                     ("bash", {"command": prior.TOOL_COMMAND,
                               "description": "Local fixture multiplication"})]
            message = {"role": "assistant", "tool_calls": [
                {"id": f"offline_search_{i}", "index": i, "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)]}
        envelope = {"id": "chatcmpl-offline-search", "created": 1, "model": prior.MODEL}
        usage = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
        if body.get("stream"):
            chunks = [
                {**envelope, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": message, "finish_reason": None}]},
                {**envelope, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}]
            payload = ("".join("data: " + json.dumps(x) + "\n\n" for x in chunks)
                       + "data: [DONE]\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.reply({**envelope, "object": "chat.completion", "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage})


def prepare(root):
    result = _prepare(root)
    config_path = root / "private/config/openscience.json"
    config = prior.base.config_for({"model": prior.MODEL, "context": 32768,
                                  "max_output": 2048, "steps": 4},
                                 "http://127.0.0.1:9000/v1")
    config["sandbox"] = {"enabled": False}
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    result["config_sha256"] = prior.sha256(config_path)
    result["offline_helper"] = helper.stage(root / "private")
    (root / "workspace/fixture-search.txt").write_text("offline_search_sentinel\n")
    return result


def snapshot(root):
    result = _snapshot(root)
    for source in (Path(__file__), Path(helper.__file__), helper.HELPER):
        target = root / "source_snapshot_v11" / source.name
        shutil.copyfile(source, target)
        target.chmod(0o400)
        if prior.sha256(target) != prior.sha256(source):
            raise RuntimeError("Offline diagnostic source changed during snapshot")
        result[str(source)] = {"sha256": prior.sha256(source), "snapshot": str(target)}
    return result


def build(root, socket_dir, name, marker):
    argv = _build(root, socket_dir, name, marker)
    return [*argv[:2], "--user", f"{os.getuid()}:{os.getgid()}", *argv[2:]]


def inspect(value, root):
    if value["Config"].get("User") != f"{os.getuid()}:{os.getgid()}":
        raise RuntimeError("Offline search actor UID differs")
    return _inspect(value, root)


def inspect_owned(name, marker, root):
    result = prior.subprocess.run(["docker", "inspect", name], text=True,
                                  capture_output=True, timeout=8, check=False)
    if result.returncode:
        if "no such object" in result.stderr.lower():
            return None
        raise RuntimeError(f"Cannot resolve attempted container: {result.stderr[-500:]}")
    values = json.loads(result.stdout)
    if not isinstance(values, list) or len(values) != 1:
        raise RuntimeError("Ambiguous Docker inspection")
    value = values[0]
    if (value.get("Name") != "/" + name or
            value.get("Config", {}).get("Labels", {}).get(prior.MARKER_LABEL) != marker or
            not re.fullmatch(r"[0-9a-f]{64}", value.get("Id", ""))):
        raise RuntimeError("Docker identity differs")
    return value["Id"], inspect(value, root)


def require_search(events_path):
    result = _bash(events_path)
    events = [json.loads(x) for x in events_path.read_text().splitlines()]
    for name, expected in (("grep", "offline_search_sentinel"), ("glob", "fixture-search.txt")):
        tools = [x["part"] for x in events if x.get("type") == "tool_use"
                 and x.get("part", {}).get("tool") == name]
        if len(tools) != 1 or tools[0]["state"].get("status") != "completed":
            raise RuntimeError(f"Native {name} did not complete exactly once")
        if expected not in tools[0]["state"].get("output", ""):
            raise RuntimeError(f"Native {name} fixture output differs")
    return result


def gate():
    _gate()
    if prior.sha256(helper.HELPER) != helper.HELPER_SHA:
        raise RuntimeError("Offline helper drift")


prior.PROPOSAL_PATH = PROPOSAL
prior.PROMPT = "Use grep and glob to find fixture-search.txt, use bash to multiply fixture inputs, then finish."
prior.FakeProvider = SearchProvider
prior.prepare = prepare
prior.snapshot_sources = snapshot
prior.build_container_command = build
prior.validate_inspect = inspect
prior.inspect_owned_name = inspect_owned
prior.require_completed_bash = require_search
prior.source_gate = gate

if __name__ == "__main__":
    prior.main()
