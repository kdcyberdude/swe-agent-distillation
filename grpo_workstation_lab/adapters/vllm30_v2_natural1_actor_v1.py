"""One bounded natural token from the frozen task #5 first prompt.

The parent starts this only after admitting the isolated V2 server. This actor
never starts a server, Docker environment, or a second request on failure.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

from vllm30_v2_capture_tap_v1 import bind_captured_completion


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/VLLM30V2NATURAL1"
ARCHIVE = LAB / "experiments/APV3FIRST5090ZERO0/capture"
SOURCE_SHA = "a254863710f1acd276d60d715bff8198a1ba315ce22ae00951ff2e0d061f8dcf"
INPUT_MANIFEST_SHA = "51167e8f532a263a377768184b10f5d40c5db3474c56981ed0eb26ad251e444a"
PROMPT_SHA = "73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e"
BASE = "http://127.0.0.1:8023/v1"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def compact(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def frozen_requests() -> tuple[dict, dict, list[int]]:
    source = (ARCHIVE / "action.request.body").read_bytes()
    manifest_raw = (ARCHIVE / "input_manifest.json").read_bytes()
    if digest(source) != SOURCE_SHA or digest(manifest_raw) != INPUT_MANIFEST_SHA:
        raise ValueError("frozen task-5 first-call input changed")
    request = json.loads(source)
    manifest = json.loads(manifest_raw)
    ids = manifest["prompt_token_ids"]
    if (request.get("max_tokens") != 1024 or request.get("model") !=
            "gemma-4-31b-it-qat-w4a16-ct" or request.get("n") != 1 or
            request.get("stream") is not False or request.get("logprobs") is not True or
            len(ids) != 1302 or digest(json.dumps(ids, separators=(",", ":")).encode()) != PROMPT_SHA):
        raise ValueError("frozen first-call contract differs")
    tokenize = {name: request[name] for name in ("model", "messages", "tools")}
    if tokenize != json.loads((ARCHIVE / "tokenize.request.body").read_bytes()):
        raise ValueError("frozen tokenize body differs")
    natural = dict(request, max_tokens=1)
    return tokenize, natural, ids


def create(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def post(endpoint: str, body: dict, prefix: str) -> tuple[int, dict]:
    request_raw = compact(body)
    create(OUT / f"{prefix}.request.body", request_raw)
    req = urllib.request.Request(BASE + endpoint, data=request_raw,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    try:
        response = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        status = response.status
        raw = response.read(8 * 1024 * 1024 + 1)
        headers = dict(response.headers.items())
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("HTTP response exceeded receipt bound")
    create(OUT / f"{prefix}.response.body", raw)
    create(OUT / f"{prefix}.http.json", compact({"status": status, "headers": headers,
                                                   "request_sha256": digest(request_raw),
                                                   "response_sha256": digest(raw)}))
    if status != 200:
        raise ValueError(f"{prefix} HTTP status {status}")
    return status, json.loads(raw)


def join(body: dict, response: dict, status: int) -> dict:
    capture = OUT / "capture"
    workers = list(capture.glob("worker-*.json"))
    terminals = list(capture.glob("terminal-*.json"))
    if len(workers) != 1 or len(terminals) != 1:
        raise ValueError("exactly one worker step and terminal required")
    step = json.loads(workers[0].read_bytes())
    terminal = json.loads(terminals[0].read_bytes())
    if step.get("pid") is None or terminal.get("pid") is None:
        raise ValueError("worker/native PID missing")
    result = bind_captured_completion(steps=[step], terminal=terminal,
                                      request_body=body, response=response,
                                      http_status=status)
    if len(result["generated_token_ids"]) != 1 or step["prompt_sha256"] != PROMPT_SHA:
        raise ValueError("one-token natural prompt witness differs")
    return {"result": result, "worker_file": workers[0].name,
            "worker_sha256": digest(workers[0].read_bytes()),
            "terminal_file": terminals[0].name,
            "terminal_sha256": digest(terminals[0].read_bytes())}


def main() -> None:
    if not OUT.is_dir() or not (OUT / "capture").is_dir():
        raise RuntimeError("parent-owned private experiment directory missing")
    tokenize, natural, expected_ids = frozen_requests()
    _, tokenized = post("/tokenize", tokenize, "tokenize")
    observed = tokenized.get("tokens")
    if observed != expected_ids or tokenized.get("count") != 1302:
        raise ValueError("live tokenizer differs from frozen 1302 IDs")
    status, response = post("/chat/completions", natural, "action")
    result = join(natural, response, status)
    create(OUT / "natural_join.json", compact(result) + b"\n")
    print(json.dumps({"status": "joined", "tokens": result["result"]["generated_token_ids"]}),
          flush=True)


if __name__ == "__main__":
    main()
