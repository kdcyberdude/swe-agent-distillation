"""Capture the pending APV2INPUTS cases from an already running vLLM server.

This command only sends /tokenize requests. It never starts a server or generates.
The output directory is exclusive; partial evidence remains there on failure.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from freeze_v2_case_inputs import DEST, MODEL_SHA, IDS
from server_worker_identity import compare


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def save(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def save_json(path: Path, value: object) -> None:
    save(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def endpoint_for(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
            or parsed.path != "/v1" or not parsed.port or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise ValueError("base URL must be a loopback http://host:port/v1 URL")
    return base_url[:-3] + "/tokenize"


def pending_cases(raw: bytes) -> list[dict]:
    manifest = json.loads(raw)
    cases = manifest.get("cases")
    if (manifest.get("status") != "awaiting_exact_server_tokenize" or
            not isinstance(cases, list) or [c.get("case_id") for c in cases] != list(IDS) or
            any(c.get("prompt_token_ids") is not None for c in cases) or
            manifest.get("source_sha256", {}).get("model.safetensors.archived_sha256") != MODEL_SHA):
        raise ValueError("expected unchanged pending APV2INPUTS cases")
    for case in cases:
        request = case.get("tokenize_request")
        digest = sha256(json.dumps(request, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False).encode())
        if digest != case.get("tokenize_request_sha256"):
            raise ValueError("pending tokenize request digest differs")
    return cases


def snapshot(name: str, args: argparse.Namespace, directory: Path) -> dict:
    command = [sys.executable, str(Path(__file__).with_name("server_worker_identity.py")),
               "capture", "--server-config", str(args.server_config),
               "--base-url", args.base_url, "--unit", args.unit,
               "--expected-workers", str(args.expected_workers),
               "--output", str(directory / name)]
    for uuid in args.expected_gpu_uuid:
        command += ["--expected-gpu-uuid", uuid]
    save_json(directory / (name + ".command.json"), command)
    subprocess.run(command, check=True)
    return json.loads((directory / name).read_text())


def post(endpoint: str, body: bytes, timeout: int) -> tuple[int, bytes]:
    request = Request(endpoint, data=body, headers={"Content-Type": "application/json"},
                      method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except HTTPError as error:
        return error.code, error.read()


def capture(args: argparse.Namespace) -> Path:
    endpoint = endpoint_for(args.base_url)
    pending_raw = args.manifest.read_bytes()
    cases = pending_cases(pending_raw)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "command.json", {
        "argv": sys.argv, "executable": sys.executable, "started_utc": utc_now(),
        "pending_manifest_path": str(args.manifest.resolve()),
        "pending_manifest_file_sha256": sha256(pending_raw),
        "server_config_path": str(args.server_config.resolve()),
        "server_config_file_sha256": sha256(args.server_config.read_bytes()),
        "model_source_sha256_provenance": "archived pending manifest identity claim; not freshly rehashed",
    })
    receipt = {"base_url": args.base_url, "endpoint": endpoint,
               "captured_utc": utc_now(), "model_source_sha256": MODEL_SHA,
               "exchanges": []}
    try:
        receipt["server_identity_before"] = snapshot("worker_before.json", args, directory)
        for case in cases:
            body = json.dumps(case["tokenize_request"], ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")
            label = case["case_id"]
            save(directory / f"{label}.request.body", body)
            status, response = post(endpoint, body, args.timeout)
            save(directory / f"{label}.response.body", response)
            row = {"case_id": label, "method": "POST", "url": endpoint,
                   "request_body": body.decode("utf-8"), "http_status": status,
                   "response_body": response.decode("utf-8")}
            receipt["exchanges"].append(row)
            save_json(directory / f"{label}.exchange.json", row)
            if status != 200:
                raise ValueError(f"{label}: /tokenize HTTP {status}")
        receipt["server_identity_after"] = snapshot("worker_after.json", args, directory)
        compare(receipt["server_identity_before"], receipt["server_identity_after"])
        if sha256(args.manifest.read_bytes()) != sha256(pending_raw):
            raise ValueError("pending manifest changed during capture")
        path = directory / "tokenize_capture.json"
        save_json(path, receipt)
        save_json(directory / "result.json", {"status": "captured", "capture_file_sha256":
                  sha256(path.read_bytes()), "finished_utc": utc_now()})
        return path
    except Exception as error:
        save_json(directory / "partial.json", receipt)
        save_json(directory / "result.json", {"status": "failed", "error": repr(error),
                  "finished_utc": utc_now()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEST)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--server-config", type=Path, required=True)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--expected-workers", type=int, required=True)
    parser.add_argument("--expected-gpu-uuid", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    if args.expected_workers < 1 or args.timeout < 1:
        parser.error("expected workers and timeout must be positive")
    path = capture(args)
    print(sha256(path.read_bytes()), path)


if __name__ == "__main__":
    main()
