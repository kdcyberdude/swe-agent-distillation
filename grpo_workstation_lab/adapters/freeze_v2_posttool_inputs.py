"""CPU-only prospective freeze for the two rich_3882 post-tool v2 inputs.

``prepare`` requires saved *real* first-call and completed-tool receipts from
separate clean resets. ``finalize`` requires saved server /tokenize exchanges.
Neither command calls a model, executes a tool, or writes an existing artifact.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from freeze_v2_case_inputs import (
    CONFIG, CONTRACT, INDEX, LAB, MODEL, ROOT, TASKS, bash_tool, digest_json,
    first_messages, sha, validate_receipt, write_exclusive,
)


IDS = ("APV2-R3882-POSTTOOL", "APV2-R3882-BOUNDARY")
DEST = LAB / "experiments/APV2POSTTOOLINPUTS/manifest.json"
FINAL = LAB / "experiments/APV2POSTTOOLINPUTS/manifest.final.json"
SNAPSHOT = ROOT / "data/snapshots/rich_3882.tgz"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _source(capture_path: Path) -> dict[str, str]:
    from freeze_v2_case_inputs import CONFIG, MODEL_SHA, RUNNER, TOOL_SOURCE

    paths = (Path(__file__), CONTRACT, INDEX, TASKS, RUNNER, CONFIG, TOOL_SOURCE,
             MODEL / "tokenizer.json", MODEL / "tokenizer_config.json",
             MODEL / "chat_template.jinja", MODEL / "config.json", SNAPSHOT,
             capture_path)
    result = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): sha(path)
              for path in paths}
    result["model.safetensors.archived_sha256"] = MODEL_SHA
    return result


def _case(capture: dict, selected: dict, initial: list[dict], snapshot_sha: str) -> dict:
    case_id = capture.get("case_id")
    _require(case_id in IDS, "unexpected case ID")
    fixed = selected[case_id]
    _require(fixed["task_number"] == 6 and fixed["instance_id"] == "rich_3882",
             "contract task selection changed")
    _require(capture.get("seed") == fixed["seed"], "fixed seed differs")
    _require(capture.get("instance_id") == "rich_3882" and
             capture.get("task_number") == 6 and
             capture.get("snapshot_sha256") == snapshot_sha,
             "task or snapshot differs")
    reset = capture.get("task_reset_identifier")
    _require(isinstance(reset, str) and reset.strip(), "clean reset identifier required")
    _require(capture.get("clean_reset") is True, "clean reset attestation required")
    _require(capture.get("verifier_internals_exposed") is False and
             capture.get("reference_solution_exposed") is False,
             "verifier/solution isolation attestation required")
    history = capture.get("agent_messages_before_second_call")
    _require(isinstance(history, list) and len(history) == 4 and
             history[:2] == initial, "original four-message agent history required")
    assistant, observation = history[2:]
    _require(isinstance(assistant, dict) and assistant.get("role") == "assistant" and
             isinstance(observation, dict) and observation.get("role") == "tool",
             "assistant action and tool observation required")
    calls = assistant.get("tool_calls")
    _require(isinstance(calls, list) and len(calls) == 1 and isinstance(calls[0], dict),
             "exactly one completed bash tool call required")
    call = calls[0]
    call_id = call.get("id")
    _require(isinstance(call_id, str) and call_id and call.get("type") == "function" and
             call.get("function", {}).get("name") == "bash" and
             observation.get("tool_call_id") == call_id,
             "bash tool call ID mismatch")
    arguments = call["function"].get("arguments")
    _require(isinstance(arguments, str), "original tool arguments required")
    args = json.loads(arguments)
    _require(isinstance(args, dict) and isinstance(args.get("command"), str) and
             args["command"].strip(), "bash command missing")
    execution = capture.get("tool_execution")
    _require(isinstance(execution, dict) and execution.get("tool_call_id") == call_id and
             execution.get("command") == args["command"] and
             execution.get("completed") is True and
             isinstance(execution.get("output"), str) and
             type(execution.get("returncode")) is int,
             "completed tool execution receipt mismatch")
    extra = observation.get("extra")
    _require(isinstance(extra, dict) and extra.get("raw_output") == execution["output"] and
             extra.get("returncode") == execution["returncode"],
             "original observation and tool execution differ")
    from freeze_v2_case_inputs import CONFIG
    import yaml
    from jinja2 import StrictUndefined, Template
    config = yaml.safe_load(CONFIG.read_text())
    model_config = config.get("model", {})
    template = model_config.get("observation_template") or (
        "{% if output.exception_info %}<exception>{{output.exception_info}}</exception>\n{% endif %}"
        "<returncode>{{output.returncode}}</returncode>\n<output>\n{{output.output}}</output>")
    rendered = Template(template, undefined=StrictUndefined).render(output=execution)
    _require(observation.get("content") == rendered, "tool observation text differs from runner template")
    first = capture.get("first_actor_exchange")
    _require(isinstance(first, dict) and first.get("completed") is True and
             first.get("request_messages") == initial and
             first.get("response_message") == {k: v for k, v in assistant.items() if k != "extra"} and
             isinstance(first.get("response_body"), str) and
             isinstance(first.get("request_body"), str) and
             isinstance(first.get("generated_token_ids"), list) and
             bool(first["generated_token_ids"]) and
             all(type(token) is int and token >= 0 for token in first["generated_token_ids"]),
             "original first actor request/response receipt differs")
    first_request = json.loads(first["request_body"])
    first_response = json.loads(first["response_body"])
    _require(first_request.get("model") == MODEL.name and
             first_request.get("messages") == initial and
             first_request.get("tools") == [bash_tool()] and
             first_response.get("choices", [{}])[0].get("message") == first["response_message"],
             "raw first actor HTTP exchange differs")
    choice = first_response["choices"][0]
    response_ids = choice.get("token_ids")
    if response_ids is None:
        response_ids = (choice.get("provider_specific_fields") or {}).get("token_ids")
    _require(response_ids == first["generated_token_ids"],
             "first actor generated IDs differ from raw response")
    prepared = [{k: v for k, v in message.items() if k != "extra"} for message in history]
    _require(capture.get("second_call_request_messages") == prepared,
             "exact original second-call request messages required")
    request = {"model": MODEL.name, "messages": prepared, "tools": [bash_tool()]}
    _require(capture.get("second_call_tokenize_request") == request,
             "second-call tokenize request differs")
    return {"case_id": case_id, "task_number": 6, "instance_id": "rich_3882",
            "seed": fixed["seed"], "call_selector": fixed["call_selector"],
            "task_reset_identifier": reset, "snapshot_sha256": snapshot_sha,
            "first_actor_exchange": first, "tool_execution": execution,
            "agent_messages_before_second_call": history,
            "second_call_request_messages": prepared,
            "tokenize_request": request, "tokenize_request_sha256": digest_json(request),
            "chat_template_settings": {"add_generation_prompt": True,
                                       "chat_template_kwargs": None},
            "sampling": {"temperature": 1, "top_p": 1, "top_k": 0,
                         "min_p": 0, "seed": fixed["seed"]},
            "output_limits": {"min_tokens": 0, "max_tokens": 1024,
                              "ignore_eos": False},
            "prompt_token_ids": None, "prompt_token_ids_sha256": None}


def prepare(capture_path: Path) -> dict:
    contract = json.loads(CONTRACT.read_text())
    _require(contract.get("schema_version") == 2 and
             json.loads(INDEX.read_text())[5] == "rich_3882", "v2 contract or index changed")
    selected = {case["case_id"]: case for case in contract["fixed_case_selection"]["cases"]}
    task = next(json.loads(line) for line in TASKS.open()
                if json.loads(line)["instance_id"] == "rich_3882")
    initial = first_messages(task)
    capture = json.loads(capture_path.read_text())
    _require(isinstance(capture, dict) and isinstance(capture.get("cases"), list) and
             len(capture["cases"]) == 2, "two original reset receipts required")
    cases = [_case(row, selected, initial, sha(SNAPSHOT)) for row in capture["cases"]]
    _require([case["case_id"] for case in cases] == list(IDS), "case order/selection differs")
    _require(cases[0]["task_reset_identifier"] != cases[1]["task_reset_identifier"],
             "separate clean reset identifiers required")
    return {"schema_version": 1, "status": "awaiting_exact_server_tokenize",
            "optimizer_or_generation_admission": False,
            "contract_sha256": sha(CONTRACT), "source_sha256": _source(capture_path),
            "task_partition": "train", "cases": cases}


def finalize(pending: dict, receipt: dict, *, capture_path: Path,
             pending_sha256: str, receipt_sha256: str) -> dict:
    _require(pending.get("status") == "awaiting_exact_server_tokenize" and
             pending == prepare(capture_path), "pending manifest or source changed")
    exchanges, comparison = validate_receipt(receipt, pending)
    _require([row.get("case_id") for row in exchanges] == list(IDS),
             "missing, duplicate or reordered tokenize cases")
    result = copy.deepcopy(pending)
    for case, row in zip(result["cases"], exchanges):
        _require(row.get("method") == "POST" and row.get("url") == receipt["endpoint"] and
                 isinstance(row.get("request_body"), str) and
                 json.loads(row["request_body"]) == case["tokenize_request"],
                 "captured tokenize request differs")
        _require(row.get("http_status") == 200 and isinstance(row.get("response_body"), str),
                 "exact /tokenize HTTP 200 response required")
        response = json.loads(row["response_body"])
        ids = response.get("tokens")
        _require(isinstance(ids, list) and ids and len(ids) <= 32768 and
                 all(type(token) is int and token >= 0 for token in ids) and
                 response.get("count") == len(ids) and
                 type(response.get("max_model_len")) is int and
                 response["max_model_len"] >= len(ids) + case["output_limits"]["max_tokens"],
                 "exact token IDs/count/context required")
        if case["case_id"] == IDS[1]:
            _require(len(ids) >= 1025, "BOUNDARY selected post-tool prompt is below 1025 IDs")
        case["prompt_token_ids"] = ids
        case["prompt_token_ids_sha256"] = digest_json(ids)
    result.update(status="frozen_before_sampling", pending_manifest_sha256=pending_sha256,
                  tokenize_capture_file_sha256=receipt_sha256,
                  tokenize_capture_sha256=digest_json(receipt),
                  tokenize_captured_utc=receipt["captured_utc"], worker_stability=comparison)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "finalize"))
    parser.add_argument("--capture", type=Path, required=True,
                        help="saved original two-reset actor/tool capture")
    parser.add_argument("--tokenize-receipt", type=Path)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--final-output", type=Path, default=FINAL)
    args = parser.parse_args()
    if args.mode == "prepare":
        write_exclusive(args.output, prepare(args.capture))
        path = args.output
    else:
        if args.tokenize_receipt is None:
            parser.error("finalize requires --tokenize-receipt")
        value = finalize(json.loads(args.output.read_text()),
                         json.loads(args.tokenize_receipt.read_text()),
                         capture_path=args.capture, pending_sha256=sha(args.output),
                         receipt_sha256=sha(args.tokenize_receipt))
        write_exclusive(args.final_output, value)
        path = args.final_output
    print(sha(path), path)


if __name__ == "__main__":
    main()
