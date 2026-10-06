"""One new postcompaction call plus recovered V1 row; completion index0 join.

The pinned completion serving source adds '-0' to the engine external request
ID. Durable HTTP, worker and terminal receipts stay unchanged. The generated
sampler binder sees an explicit private response ID projection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import native_current_density_probe_v1 as prior

SOURCE_PATHS = (*prior.SOURCE_PATHS, Path(__file__))


def native_join(binding, body, response, parsed):
    prior.require(isinstance(body["prompt"], list) and bool(body["prompt"])
        and all(type(token) is int for token in body["prompt"])
        and body["n"] == 1 and len(response["choices"]) == 1
        and response["choices"][0]["index"] == 0,
        "Only exact single integer prompt/choice index0 completion mapping admitted")
    serving = prior.ROOT / "benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py"
    prior.require(prior.sha(serving) == binding["source_sha256"][str(serving.relative_to(prior.ROOT))]
        and serving.read_text().count('request_id_item = f"{request_id}-{i}"') == 1,
        "Pinned completion prompt-index mapping changed")
    external = response["id"] + "-0"
    private_response = {**response, "id": external}
    private_parsed = {**parsed, "generated_only_binding_response": {
        **parsed["generated_only_binding_response"], "id": external}}
    joined = prior.native_join(binding, body, private_response, private_parsed)
    return {**joined, "completion_request_id_mapping": {
        "kind": "installed_single_completion_prompt_index0",
        "raw_HTTP_response_id": response["id"], "engine_external_request_id": external,
        "durable_receipts_modified": False, "private_generated_response_ID_projection": True}}


def preflight(path):
    path = Path(path).resolve()
    binding = prior.load(path)
    prior.require(path.is_relative_to(prior.LAB / "experiments") and binding.get("schema_version") == 1
        and binding.get("root_authorized_once") is True and binding.get("request_count") == 1
        and binding.get("case_index") == 1 and binding.get("hard_timeout_seconds") == 600
        and binding.get("optimizer_admission") is False,
        "Root-admitted one-new-request successor manifest required")
    for source in SOURCE_PATHS:
        relative = str(source.relative_to(prior.ROOT))
        prior.require(binding["source_sha256"].get(relative) == prior.sha(source), "Changed source pin: " + relative)
    prior.require(binding["selected_case_configuration"] == {"path": str(prior.selected.CONFIG), "sha256": prior.CONFIG_SHA}
        and prior.sha(prior.selected.CONFIG) == prior.CONFIG_SHA, "Original immutable selected cases changed")
    cases = prior.selected.selected_cases(prior.load(prior.selected.CONFIG))
    prior.checkpoint_gate(binding["current_checkpoint_full_hash_and_identity"])
    recovery = prior.checked(binding["saved_case0_recovery"])
    prior.require(recovery["status"] == "saved_actual_case0_recovered_completion_index0_join"
        and recovery["new_HTTP_requests"] == 0 and recovery["case_index"] == 0
        and recovery["row"]["original_behavior_scores_immutable"] == cases[0]["server_scores"]
        and len(recovery["row"]["current_native_prompt_logprobs"]) == 35
        and recovery["original_service_owner"] == binding["acting"]["original_service_owner"],
        "Exact saved V1 case0/current actor recovery required")
    return binding, cases[1], recovery


def run(path, output):
    binding, case, recovery = preflight(path)
    output = Path(output).resolve()
    prior.require(output.is_relative_to(Path(path).resolve().parent) and not output.exists(), "Fresh successor output required")
    output.mkdir(mode=0o700)
    start = time.monotonic()
    result = {"kind": "actual_native_current_density_two_case_probe_v2", "schema_version": 1,
        "status": "started", "manifest_sha256": prior.sha(path), "new_HTTP_requests": 0,
        "saved_case0_recovery": binding["saved_case0_recovery"], "optimizer_admission": False,
        "whole_K6_training_admission": False, "custom_learner_parity_passed": False,
        "thresholds_unchanged": prior.THRESHOLDS}
    def timeout_handler(_number, _frame):
        raise TimeoutError("Hard 600-second successor bound reached")
    previous = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(600)
    try:
        prior.service_gate(binding)
        body = prior.request_body(case)
        encoded = json.dumps(body, separators=(",", ":")).encode()
        prior.save(output / "case_1_request.json", body)
        request = Request(prior.BASE_URL + "/completions", encoded, {"Content-Type": "application/json"})
        try:
            with build_opener(prior.NoRedirect).open(request, timeout=500) as stream:
                raw, status = stream.read(8 * 1024 * 1024 + 1), stream.status
        except HTTPError as error:
            raw, status = error.read(8 * 1024 * 1024 + 1), error.code
        prior.require(len(raw) <= 8 * 1024 * 1024, "Bounded response exceeded")
        prior.save(output / "case_1_actual_HTTP.json", {"http_status": status,
            "endpoint": prior.BASE_URL + "/completions", "request_body_utf8": encoded.decode(),
            "response_body_utf8": raw.decode(), "request_body_sha256": hashlib.sha256(encoded).hexdigest(),
            "response_body_sha256": hashlib.sha256(raw).hexdigest()})
        result["new_HTTP_requests"] = 1
        prior.require(status == 200, "Actual native HTTP request failed")
        response = json.loads(raw)
        parsed = prior.parse_response(case, body, response)
        joined = native_join(binding, body, response, parsed)
        prior.service_gate(binding)
        row = {"case_index": 1, "case_label": case["case_label"], "rollout_id": case["rollout_id"],
            "episode_segment_index": case["episode_segment_index"], "resum_segment_index": case["resum_segment_index"],
            "original_behavior_scores_immutable": case["server_scores"],
            "current_native_prompt_logprobs": parsed["current_native_prompt_logprobs"],
            "action_positions": case["action_positions"], "prompt_tokens": len(body["prompt"]),
            "combined_tokens": len(body["prompt"]) + 1, "response_id": response["id"],
            "parity": prior.parity(parsed["current_native_prompt_logprobs"], case["server_scores"]), "joined": joined}
        prior.save(output / "case_1_verified.json", row)
        rows = [recovery["row"], row]
        metrics = prior.parity([x for value in rows for x in value["current_native_prompt_logprobs"]],
                              [x for value in rows for x in value["original_behavior_scores_immutable"]])
        result.update(status="complete_saved_case0_plus_one_new_case1_native_current_density", selected_action_tokens=324,
            rows=rows, aggregate_parity=metrics, every_case_strict_pass=all(value["parity"]["strict_selected_actions_pass"] for value in rows),
            original_failed_V1_preserved=True, current_density_independently_recomputed=True,
            original_behavior_scores_replaced=False, prompt_density_sampler_tapped=False,
            extra_generated_tokens_all3PP_zero_LoRA_joined=True,
            scope="324 original actions, one saved request and one new request, same unchanged base actor. No optimizer or custom learner qualification.")
    except BaseException:
        result.update(status="failed_preserved", error=traceback.format_exc(limit=20))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        result["elapsed_seconds"] = time.monotonic() - start
        prior.save(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.preflight_only:
        preflight(args.manifest)
        print(json.dumps({"status": "CPU_successor_preflight_pass", "new_HTTP_requests": 0}))
    else:
        prior.require(args.output_dir is not None, "Fresh output required")
        value = run(args.manifest, args.output_dir)
        print(json.dumps({key: value[key] for key in ("status", "new_HTTP_requests", "selected_action_tokens", "aggregate_parity")}))
