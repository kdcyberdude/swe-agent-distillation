"""Capture frozen APV2 task #5 action calls from an already running vLLM server.

Uses the ordinary chat endpoint, including its chat template, reasoning and tool
parser. An integer-ID /v1/completions call against saved /tokenize IDs would
bypass that actor path; it is only a fallback diagnostic, not this capture.
A successful receipt requires every generated ID and raw model logprob.
The directory is exclusive and partial HTTP evidence is retained on failure.
This captures process/configuration continuity, not resident weight bytes or
learner parity. It never authorizes an optimizer update.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from server_identity import MODEL
from server_worker_identity import compare


MANIFEST_SHA256 = "41f8772a5901be8a2b9833e9f767e7eaf4ad6aa34b674af0b8bc3d4342bd9793"
CONTRACT_SHA256 = "190aa164ecbfa6e2ca43042a53d7abdf76ed95cd30f724aad8563eba56832a8f"
CASE_IDS = ("APV2-F14301-FIRST", "APV2-F14301-LONG128")
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "experiments/APV2INPUTS/manifest.final.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def save(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def save_json(path: Path, value: object) -> None:
    save(path, (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode())


def validate_manifest(raw: bytes) -> list[dict]:
    if digest(raw) != MANIFEST_SHA256:
        raise ValueError("Frozen manifest SHA256 differs")
    manifest = json.loads(raw)
    cases = manifest.get("cases")
    if (manifest.get("status") != "frozen_before_sampling" or
            manifest.get("contract_sha256") != CONTRACT_SHA256 or
            not isinstance(cases, list) or
            [case.get("case_id") for case in cases] != list(CASE_IDS)):
        raise ValueError("Frozen APV2 task #5 case set differs")
    for case, expected_seed, expected_min, expected_max, expected_ignore in zip(
            cases, (202609281751, 202609281753), (0, 128), (1024, 128), (False, True)):
        ids = case.get("prompt_token_ids")
        request = case.get("tokenize_request")
        if (case.get("task_number") != 5 or case.get("instance_id") != "fastapi_14301" or
                not isinstance(ids, list) or not ids or
                any(type(token) is not int or token < 0 for token in ids) or
                digest(json.dumps(ids, separators=(",", ":")).encode()) != case.get("prompt_token_ids_sha256") or
                not isinstance(request, dict) or request.get("model") != MODEL or
                not isinstance(request.get("messages"), list) or not request["messages"] or
                not isinstance(request.get("tools"), list) or not request["tools"] or
                case.get("sampling") != {"temperature": 1, "top_p": 1, "top_k": 0,
                                          "min_p": 0, "seed": expected_seed} or
                case.get("output_limits") != {"min_tokens": expected_min,
                                               "max_tokens": expected_max,
                                               "ignore_eos": expected_ignore} or
                case.get("chat_template_settings") != {"add_generation_prompt": True,
                                                       "chat_template_kwargs": None}):
            raise ValueError(f"Frozen case fields differ: {case.get('case_id')}")
    return cases


def validate_server(config_raw: bytes, base_url: str, expected_workers: int) -> None:
    config = json.loads(config_raw)
    argv = config.get("argv")
    parsed = urlsplit(base_url)
    if (parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or
            not parsed.port or parsed.path != "/v1" or parsed.query or parsed.fragment or
            parsed.username or parsed.password):
        raise ValueError("Base URL must be loopback http://host:port/v1")
    if (config.get("vllm_version") != "0.30.0" or not isinstance(argv, list) or
            "--lora-modules" in argv or argv.count("--logprobs-mode") != 1 or
            argv[argv.index("--logprobs-mode") + 1] != "raw_logprobs" or
            argv[argv.index("--served-model-name") + 1] != MODEL or
            argv[argv.index("--host") + 1] != parsed.hostname or
            argv[argv.index("--port") + 1] != str(parsed.port) or
            int(argv[argv.index("--pipeline-parallel-size") + 1]) != expected_workers):
        raise ValueError("Server config lacks exact base policy and raw logprobs")


def chat_request(case: dict) -> dict:
    sampling = case["sampling"]
    limits = case["output_limits"]
    return {**case["tokenize_request"], "add_generation_prompt": True,
            "chat_template_kwargs": None, "n": 1, "stream": False,
            "temperature": sampling["temperature"], "top_p": sampling["top_p"],
            "top_k": sampling["top_k"], "min_p": sampling["min_p"],
            "seed": sampling["seed"], "max_tokens": limits["max_tokens"],
            "min_tokens": limits["min_tokens"], "ignore_eos": limits["ignore_eos"],
            "frequency_penalty": 0.0, "presence_penalty": 0.0,
            "repetition_penalty": 1.0, "watermarking": False, "stop": [],
            "stop_token_ids": [], "truncate_prompt_tokens": None,
            "logprobs": True, "top_logprobs": 1,
            "return_token_ids": True, "return_tokens_as_token_ids": True,
            "include_reasoning": True, "skip_special_tokens": False,
            "spaces_between_special_tokens": True}


def parse_response(response: dict, case: dict) -> dict:
    ids = case["prompt_token_ids"]
    if (response.get("model") != MODEL or response.get("prompt_token_ids") != ids or
            not isinstance(response.get("choices"), list) or len(response["choices"]) != 1):
        raise ValueError("Model, exact prompt IDs, or choice count differs")
    choice = response["choices"][0]
    generated = choice.get("token_ids")
    limit = case["output_limits"]
    if (choice.get("index") != 0 or not isinstance(generated, list) or not generated or
            any(type(token) is not int or token < 0 for token in generated) or
            len(generated) > limit["max_tokens"] or len(generated) < limit["min_tokens"]):
        raise ValueError("Generated IDs are missing, invalid, or outside frozen limits")
    if case["case_id"] == CASE_IDS[1] and (len(generated) != 128 or choice.get("finish_reason") != "length"):
        raise ValueError("LONG128 did not generate exactly 128 tokens to length cap")
    if case["case_id"] == CASE_IDS[0] and choice.get("finish_reason") not in ("stop", "tool_calls"):
        raise ValueError("FIRST action did not complete naturally within its output cap")
    content = (choice.get("logprobs") or {}).get("content")
    if not isinstance(content, list) or len(content) != len(generated):
        raise ValueError("Per-token logprobs missing or filtered (including reasoning/tool syntax)")
    scores = []
    for token_id, row in zip(generated, content):
        score = row.get("logprob") if isinstance(row, dict) else None
        if (not isinstance(row, dict) or row.get("token") != f"token_id:{token_id}" or
                type(score) not in (int, float) or not math.isfinite(score) or score <= -9999):
            raise ValueError("Generated ID and finite raw selected logprob do not align")
        scores.append(score)
    usage = response.get("usage") or {}
    if (usage.get("prompt_tokens") != len(ids) or
            usage.get("completion_tokens") != len(generated)):
        raise ValueError("Usage differs from exact prompt/generated IDs")
    return {"prompt_token_ids": ids, "generated_token_ids": generated,
            "selected_raw_model_logprobs": scores, "finish_reason": choice.get("finish_reason"),
            "response_id": response.get("id"), "usage": usage}


def snapshot(name: str, args: argparse.Namespace, directory: Path) -> dict:
    command = [sys.executable, str(Path(__file__).with_name("server_worker_identity.py")),
               "capture", "--server-config", str(args.server_config), "--base-url", args.base_url,
               "--unit", args.unit, "--expected-workers", str(args.expected_workers),
               "--output", str(directory / name)]
    for uuid in args.expected_gpu_uuid:
        command += ["--expected-gpu-uuid", uuid]
    save_json(directory / (name + ".command.json"), command)
    subprocess.run(command, check=True)
    return json.loads((directory / name).read_text())


def post(url: str, body: bytes, timeout: int) -> tuple[int, bytes]:
    try:
        with urlopen(Request(url, body, {"Content-Type": "application/json"}, method="POST"),
                     timeout=timeout) as stream:
            return stream.status, stream.read()
    except HTTPError as error:
        return error.code, error.read()


def capture(args: argparse.Namespace) -> Path:
    manifest_raw = args.manifest.read_bytes()
    cases = validate_manifest(manifest_raw)
    config_raw = args.server_config.read_bytes()
    validate_server(config_raw, args.base_url, args.expected_workers)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    save_json(directory / "command.json", {"argv": sys.argv, "executable": sys.executable,
              "started_utc": now(), "manifest_path": str(args.manifest.resolve()),
              "manifest_sha256": digest(manifest_raw),
              "server_config_path": str(args.server_config.resolve()),
              "server_config_sha256": digest(config_raw), "policy_condition": "zero_adapter"})
    receipt = {"schema_version": 1, "status": "incomplete", "manifest_sha256": digest(manifest_raw),
               "contract_sha256": CONTRACT_SHA256, "endpoint": args.base_url + "/chat/completions",
               "policy_condition": "zero_adapter", "logprobs_mode": "raw_logprobs",
               "loaded_bytes_verified": False, "qualified_for_optimizer": False, "cases": []}
    try:
        receipt["worker_before"] = snapshot("worker_before.json", args, directory)
        for case in cases:
            label = case["case_id"]
            body = json.dumps(chat_request(case), ensure_ascii=False, separators=(",", ":")).encode()
            save(directory / f"{label}.request.body", body)
            status, raw_response = post(receipt["endpoint"], body, args.timeout)
            save(directory / f"{label}.response.body", raw_response)
            exchange = {"case_id": label, "method": "POST", "url": receipt["endpoint"],
                        "request_body_sha256": digest(body), "response_body_sha256": digest(raw_response),
                        "http_status": status}
            save_json(directory / f"{label}.exchange.json", exchange)
            if status != 200:
                raise ValueError(f"{label}: HTTP {status}")
            selected = parse_response(json.loads(raw_response), case)
            receipt["cases"].append({"case_id": label, "seed": case["sampling"]["seed"],
                                     "request_body_sha256": digest(body),
                                     "response_body_sha256": digest(raw_response), **selected})
        receipt["worker_after"] = snapshot("worker_after.json", args, directory)
        receipt["worker_stability"] = compare(receipt["worker_before"], receipt["worker_after"])
        if digest(args.manifest.read_bytes()) != MANIFEST_SHA256 or digest(args.server_config.read_bytes()) != digest(config_raw):
            raise ValueError("Manifest or server configuration changed during capture")
        receipt["status"] = "captured"
        receipt["finished_utc"] = now()
        result = directory / "action_capture.json"
        save_json(result, receipt)
        save_json(directory / "result.json", {"status": "captured", "capture_sha256": digest(result.read_bytes()),
                                                  "finished_utc": now()})
        return result
    except Exception as error:
        receipt["error"] = repr(error)
        receipt["finished_utc"] = now()
        save_json(directory / "partial.json", receipt)
        save_json(directory / "result.json", {"status": "failed", "error": repr(error), "finished_utc": now()})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--server-config", required=True, type=Path)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--expected-workers", type=int, required=True)
    parser.add_argument("--expected-gpu-uuid", action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=300)
    args = parser.parse_args()
    if args.expected_workers < 1 or len(args.expected_gpu_uuid) != args.expected_workers or args.timeout < 1:
        parser.error("expected worker/UUID count and timeout must be positive")
    path = capture(args)
    print(digest(path.read_bytes()), path)


if __name__ == "__main__":
    main()
