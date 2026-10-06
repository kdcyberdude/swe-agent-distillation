"""Freeze the two predeclared fastapi_14301 v2 first-call inputs.

``prepare`` is CPU-only. ``finalize`` consumes saved /tokenize exchanges; neither
command contacts a model server or samples a completion.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
CONTRACT = LAB / "configs/action_parity_contract_v2.json"
TASKS = ROOT / "data/tasks.jsonl"
INDEX = ROOT / "benchmarks/task_ids.json"
RUNNER = ROOT / "benchmarks/run_one.py"
CONFIG = ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/config/benchmarks/swebench.yaml"
TOOL_SOURCE = ROOT / "benchmarks/vendor/mini-swe-agent/src/minisweagent/models/utils/actions_toolcall.py"
MODEL = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
DEST = LAB / "experiments/APV2INPUTS/manifest.json"
FINAL = LAB / "experiments/APV2INPUTS/manifest.final.json"
IDS = ("APV2-F14301-FIRST", "APV2-F14301-LONG128")
MODEL_SHA = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode()).hexdigest()


def first_messages(task: dict) -> list[dict]:
    import yaml
    from jinja2 import StrictUndefined, Template

    agent = yaml.safe_load(CONFIG.read_text())["agent"]
    prompt = task["problem_statement"]
    if task.get("hints_text", "").strip():
        prompt += "\n\nHints:\n" + task["hints_text"].strip()
    return [{"role": role, "content": Template(agent[key].replace("/testbed", "/workspace"),
                                                   undefined=StrictUndefined).render(task=prompt)}
            for role, key in (("system", "system_template"), ("user", "instance_template"))]


def bash_tool() -> dict:
    # Import the production schema, rather than maintaining another copy.
    import sys
    sys.path.insert(0, str(ROOT / "benchmarks/vendor/mini-swe-agent/src"))
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL
    return BASH_TOOL


def local_tokenizer_candidate(messages: list[dict], tools: list[dict]) -> list[int]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    result = tokenizer.apply_chat_template(messages, tools=tools,
                                           add_generation_prompt=True, tokenize=True)
    ids = result["input_ids"] if isinstance(result, Mapping) else result
    if not isinstance(ids, list) or not ids or any(type(token) is not int for token in ids):
        raise ValueError("local tokenizer did not return flat integer IDs")
    return ids


def prepare() -> dict:
    contract = json.loads(CONTRACT.read_text())
    if contract["schema_version"] != 2 or json.loads(INDEX.read_text())[4] != "fastapi_14301":
        raise ValueError("v2 contract or canonical task index changed")
    selected = {case["case_id"]: case for case in contract["fixed_case_selection"]["cases"]}
    task = next(json.loads(line) for line in TASKS.open()
                if json.loads(line)["instance_id"] == "fastapi_14301")
    messages, tools = first_messages(task), [bash_tool()]
    local_ids = local_tokenizer_candidate(messages, tools)
    if any(selected[id_]["task_number"] != 5 or selected[id_]["instance_id"] != "fastapi_14301"
           for id_ in IDS):
        raise ValueError("fixed case selection changed")
    source = {str(p.relative_to(ROOT)): sha(p) for p in
              (Path(__file__), CONTRACT, INDEX, TASKS, RUNNER, CONFIG, TOOL_SOURCE,
               MODEL / "tokenizer.json", MODEL / "tokenizer_config.json",
               MODEL / "chat_template.jinja", MODEL / "config.json")}
    # The archived source hash is an identity claim, not a fresh 22-GiB rehash.
    source["model.safetensors.archived_sha256"] = MODEL_SHA
    cases = []
    for id_ in IDS:
        case = selected[id_]
        request = {"model": MODEL.name, "messages": messages, "tools": tools}
        cases.append({"case_id": id_, "task_number": 5, "instance_id": "fastapi_14301",
                      "seed": case["seed"], "call_selector": case["call_selector"],
                      "task_reset_identifier": digest_json({"task": "fastapi_14301",
                                                          "snapshot": sha(ROOT / "data/snapshots/fastapi_14301.tgz"),
                                                          "seed": case["seed"]}),
                      "tokenize_request": request, "tokenize_request_sha256": digest_json(request),
                      "local_tokenizer_candidate": {"count": len(local_ids),
                                                    "sha256": digest_json(local_ids),
                                                    "authority": "diagnostic_only"},
                      "chat_template_settings": {"add_generation_prompt": True,
                                                 "chat_template_kwargs": None},
                      "sampling": {"temperature": 1, "top_p": 1, "top_k": 0,
                                   "min_p": 0, "seed": case["seed"]},
                      "output_limits": ({"min_tokens": 128, "max_tokens": 128,
                                         "ignore_eos": True} if id_.endswith("LONG128") else
                                        {"min_tokens": 0, "max_tokens": 1024,
                                         "ignore_eos": False}),
                      "prompt_token_ids": None, "prompt_token_ids_sha256": None})
    return {"schema_version": 1, "status": "awaiting_exact_server_tokenize",
            "optimizer_or_generation_admission": False, "contract_sha256": sha(CONTRACT),
            "source_sha256": source, "task_partition": "train", "cases": cases}


def validate_receipt(receipt: dict, manifest: dict) -> tuple[list[dict], dict]:
    base = receipt.get("base_url")
    parsed = urlsplit(base) if isinstance(base, str) else None
    if (parsed is None or parsed.scheme != "http" or
            parsed.hostname not in ("127.0.0.1", "localhost", "::1") or
            parsed.path.rstrip("/") != "/v1" or not parsed.port):
        raise ValueError("tokenize receipt requires a loopback /v1 base URL")
    endpoint = base.rstrip("/")[:-3] + "/tokenize"
    if receipt.get("endpoint") != endpoint or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)",
            str(receipt.get("captured_utc", ""))):
        raise ValueError("tokenize endpoint or UTC capture time missing")
    before, after = receipt.get("server_identity_before"), receipt.get("server_identity_after")
    if not isinstance(before, dict) or not isinstance(after, dict):
        raise ValueError("before/after server identity receipts required")
    for identity in (before, after):
        if (identity.get("attestation_level") != "process_and_configuration_only" or
                identity.get("loaded_bytes_verified") is not False or
                identity.get("base_url") != base or
                identity.get("served_alias") != MODEL.name or
                identity.get("logprobs_mode") != "raw_logprobs" or
                not identity.get("server_config_sha256") or
                not identity.get("vllm_source_sha256") or
                not identity.get("gpu_workers") or
                not identity.get("processes") or
                not identity.get("models_response")):
            raise ValueError("server identity receipt incomplete or wrong policy")
        models = identity["models_response"].get("data", [])
        if not any(row.get("id") == MODEL.name and
                   row.get("root") == str(MODEL) and
                   row.get("max_model_len", 0) >= 65536 for row in models):
            raise ValueError("/models does not attest the selected alias and context")
    # Reuse the existing process/source/model-card continuity check.
    import sys
    sys.path.insert(0, str(LAB / "adapters"))
    from server_worker_identity import compare
    comparison = compare(before, after)
    if comparison["status"] != "stable_process_configuration":
        raise ValueError("server workers changed during tokenization")
    if receipt.get("model_source_sha256") != MODEL_SHA:
        raise ValueError("archived on-disk model source digest differs")
    exchanges = receipt.get("exchanges")
    if not isinstance(exchanges, list) or len(exchanges) != len(IDS):
        raise ValueError("two saved HTTP exchanges required")
    return exchanges, comparison


def finalize(manifest: dict, receipt: dict, *, pending_sha256: str,
             capture_sha256: str) -> dict:
    if manifest["status"] != "awaiting_exact_server_tokenize":
        raise ValueError("pending manifest required")
    if manifest != prepare():
        raise ValueError("source files or task input changed since prepare")
    exchanges, comparison = validate_receipt(receipt, manifest)
    by_id = {row.get("case_id"): row for row in exchanges}
    if set(by_id) != set(IDS):
        raise ValueError("missing, duplicate or extra tokenize case")
    for case in manifest["cases"]:
        row = by_id[case["case_id"]]
        if (row.get("method") != "POST" or row.get("url") != receipt["endpoint"] or
                not isinstance(row.get("request_body"), str) or
                json.loads(row["request_body"]) != case["tokenize_request"]):
            raise ValueError("captured /tokenize request differs")
        if row.get("http_status") != 200 or not isinstance(row.get("response_body"), str):
            raise ValueError("/tokenize HTTP 200 raw response required")
        response = json.loads(row["response_body"])
        ids = response.get("tokens")
        if (not isinstance(ids, list) or not ids or len(ids) > 32768 or
                any(type(token) is not int or token < 0 for token in ids) or
                response.get("count") != len(ids) or
                type(response.get("max_model_len")) is not int or
                response["max_model_len"] < len(ids) + case["output_limits"]["max_tokens"]):
            raise ValueError("/tokenize lacks exact integer IDs and matching count")
        case["prompt_token_ids"] = ids
        case["prompt_token_ids_sha256"] = digest_json(ids)
    if manifest["cases"][0]["prompt_token_ids"] != manifest["cases"][1]["prompt_token_ids"]:
        raise ValueError("two fresh first calls must have the same prompt IDs")
    manifest["status"] = "frozen_before_sampling"
    manifest["optimizer_or_generation_admission"] = False
    manifest["pending_manifest_sha256"] = pending_sha256
    manifest["tokenize_capture_file_sha256"] = capture_sha256
    manifest["tokenize_capture_sha256"] = digest_json(receipt)
    manifest["tokenize_endpoint"] = receipt["endpoint"]
    manifest["tokenize_captured_utc"] = receipt["captured_utc"]
    manifest["server_identity_before_sha256"] = digest_json(receipt["server_identity_before"])
    manifest["server_identity_after_sha256"] = digest_json(receipt["server_identity_after"])
    manifest["worker_stability"] = comparison
    return manifest


def write_exclusive(path: Path, value: dict) -> None:
    """Create a final artifact atomically without replacing an earlier freeze."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    if path.exists():
        raise FileExistsError(path)
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "finalize"))
    parser.add_argument("--capture", type=Path, help="JSON receipt with saved HTTP exchanges and server identity")
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--final-output", type=Path, default=FINAL)
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.output.exists():
            raise FileExistsError(args.output)
        value = prepare()
        write_exclusive(args.output, value)
        path = args.output
    else:
        if not args.capture:
            parser.error("finalize requires --capture")
        value = finalize(json.loads(args.output.read_text()), json.loads(args.capture.read_text()),
                         pending_sha256=sha(args.output), capture_sha256=sha(args.capture))
        write_exclusive(args.final_output, value)
        path = args.final_output
    print(sha(path), path)


if __name__ == "__main__":
    main()
