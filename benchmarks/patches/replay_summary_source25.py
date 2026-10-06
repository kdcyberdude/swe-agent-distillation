"""Replay one archived rich_4070 compaction prompt with a stricter summary instruction.

This reads the diagnostic artifacts and writes to a new output directory. It does not
load the runner, change an episode workspace, or append to diagnostic logs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTIC = ROOT / "benchmarks/results/resum/resum-native32k-summary-diagnostic-v1"
SOURCE = DIAGNOSTIC / "summary32k/rich_4070"
PATCH = ROOT / "benchmarks/patches/resum_summary_fidelity_prompt.patch"
ANCHOR = "Aim for at most 1,500 tokens. Do not include code blocks or proposed file edits.\n"
ADDITION = ("Report failed commands and their effects. Call an edit verified only after a syntax\n"
            "check or test passes; otherwise label it attempted and state what remains unchecked.\n")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archived_line(path: Path, predicate) -> tuple[dict, bytes]:
    with path.open("rb") as stream:
        for line in stream:
            record = json.loads(line)
            if predicate(record):
                return record, line
    raise ValueError(f"Expected archived record missing from {path}")


def build_request() -> tuple[dict, dict]:
    request_record, request_line = archived_line(
        SOURCE / "context_requests.jsonl",
        lambda row: row.get("request_kind") == "summary" and
        row.get("source_end") == 25 and row.get("attempt") == 1)
    event, event_line = archived_line(
        SOURCE / "context_events.jsonl",
        lambda row: row.get("event") == "compaction" and row.get("source_end") == 25)
    manifest_bytes = (DIAGNOSTIC / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    plan = manifest["plan"]
    messages = json.loads(json.dumps(request_record["messages"]))
    original_system = messages[0]["content"]
    if original_system.count(ANCHOR) != 1:
        raise ValueError("Archived summary system prompt differs from expected baseline")
    patch_text = PATCH.read_text()
    if not all("+" + line in patch_text for line in ADDITION.splitlines()):
        raise ValueError("Prompt patch and replay instruction differ")
    messages[0]["content"] = original_system.replace(ANCHOR, ANCHOR + ADDITION)
    body = {
        "model": request_record["served_model"],
        "messages": messages,
        "max_tokens": request_record["max_tokens"],
        "temperature": plan["temperature"],
        "top_p": plan["top_p"],
        "seed": plan["seed"],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    evidence = {
        "experiment_id": "resum-native32k-summary-source25-replay-v1",
        "source_experiment_id": manifest["experiment_id"],
        "task_id": "rich_4070",
        "source_end": 25,
        "source_request_sha256": sha256(request_line),
        "source_event_sha256": sha256(event_line),
        "source_manifest_sha256": sha256(manifest_bytes),
        "source_server_config_sha256": sha256((SOURCE / "server_config.json").read_bytes()),
        "prompt_patch_sha256": sha256(PATCH.read_bytes()),
        "archived_input_tokens": request_record["input_tokens"],
        "archived_output_tokens": event["output_tokens"],
        "archived_finish_reason": event["finish_reason"],
        "archived_summary": event["summary"],
    }
    return body, evidence


def post_json(url: str, body: dict) -> bytes:
    data = json.dumps(body, ensure_ascii=False).encode()
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=300) as response:
        return response.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True,
                        help="Running native-32k vLLM URL, e.g. http://127.0.0.1:8010/v1")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New, empty directory outside the source diagnostic")
    args = parser.parse_args()
    source = SOURCE.resolve()
    target = args.output_dir.resolve()
    if target == source or source in target.parents or DIAGNOSTIC.resolve() in target.parents:
        parser.error("Output directory must be outside the source diagnostic")
    body, evidence = build_request()
    target.mkdir(parents=True, exist_ok=False)
    request_bytes = (json.dumps(body, indent=2, ensure_ascii=False) + "\n").encode()
    (target / "request.json").write_bytes(request_bytes)
    evidence["request_sha256"] = sha256(request_bytes)
    server_root = args.base_url.rstrip("/")
    if server_root.endswith("/v1"):
        server_root = server_root[:-3]
    tokenize_body = {"model": body["model"], "messages": body["messages"],
                     "chat_template_kwargs": body["chat_template_kwargs"]}
    try:
        tokenize_bytes = post_json(server_root + "/tokenize", tokenize_body)
        (target / "tokenize_response.json").write_bytes(tokenize_bytes)
        token_count = int(json.loads(tokenize_bytes)["count"])
        evidence["replay_input_tokens"] = token_count
        evidence["tokenize_response_sha256"] = sha256(tokenize_bytes)
        if token_count + body["max_tokens"] > 32768 - 256:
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
