"""CPU verify raw CURRENT density from forced native autoregressive replay.

`verify_call(binding, case, http_spec)` returns every original action's observed
current policy logprob. Forced replay logprob zero is never used as that value.
"""
import argparse
import hashlib
import json
import math
import signal
import time
import traceback
from pathlib import Path
from types import FunctionType
from urllib.error import HTTPError
from urllib.request import Request, build_opener

import native_autoregressive_trace_bridge_v1 as bridge
import native_current_density_probe_v1 as source


def verify_density_rows(case, body, response, workers, raw):
    n = len(case["generated"])
    source.require(body["prompt"] == case["prompt"] and body["max_tokens"] == n
        and body["echo"] is False and body["logprobs"] == 0 and body["ignore_eos"] is True
        and body["add_special_tokens"] is False and body["return_token_ids"] is True
        and body["return_tokens_as_token_ids"] is True and len(case["prompt"]) + n <= 32768,
        "Exact complete original P/T trace controls required")
    source.require(all(body.get(key) == value for key, value in {
        "temperature": 1, "top_p": 1, "top_k": 0, "min_p": 0, "n": 1, "stream": False,
        "presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1}.items()),
        "Unmodified raw current-policy request controls required")
    source.require(response["model"] == body["model"] and len(response["choices"]) == 1,
        "Exact current-policy response required")
    choice = response["choices"][0]
    logs = choice["logprobs"]["token_logprobs"]
    source.require(choice["index"] == 0 and choice["prompt_token_ids"] == case["prompt"]
        and choice["token_ids"] == case["generated"]
        and choice["logprobs"]["tokens"] == [f"token_id:{token}" for token in case["generated"]]
        and len(logs) == n and response["usage"]["prompt_tokens"] == len(case["prompt"])
        and response["usage"]["completion_tokens"] == n
        and response["usage"]["total_tokens"] == len(case["prompt"]) + n
        and [row["position"] for row in workers] == [row["position"] for row in raw] == list(range(n)),
        "Full committed trace/token/position scope differs")
    current = []
    for i, (worker, observation, token, http_score) in enumerate(zip(workers, raw, case["generated"], logs, strict=True)):
        value = observation["raw_current_model_logprob"]
        source.require(type(value) in (float, int) and math.isfinite(value) and value <= 0
            and worker["selected_token_id"] == observation["selected_token_id"] == token
            and worker["native_request_id"] == observation["native_request_id"]
            and worker["raw_current_model_logprob"] == value and abs(http_score - value) <= 1e-6
            and worker["forced_replay_not_behavior_sampling"] is True
            and observation["forced_replay_not_behavior_sampling"] is True
            and worker["forced_replay_sampling_logprob"] == observation["forced_replay_sampling_logprob"] == 0
            and observation["raw_logits_bytes_unchanged"] is True
            and observation["raw_logits_sha256_before"] == observation["raw_logits_sha256_after"]
            and worker["old_behavior_scores_used_as_current"] is False
            and observation["old_behavior_scores_used_as_current"] is False,
            "Actual raw CURRENT policy density or unchanged-logit proof differs at " + str(i))
        current.append(value)
    return current


def verify_call(binding, case, http_spec):
    http = source.checked(http_spec)
    source.require(http["http_status"] == 200, "Actual native trace HTTP request failed")
    request_bytes, response_bytes = http["request_body_utf8"].encode(), http["response_body_utf8"].encode()
    source.require(hashlib.sha256(request_bytes).hexdigest() == http["request_body_sha256"]
        and hashlib.sha256(response_bytes).hexdigest() == http["response_body_sha256"], "Raw HTTP body hash differs")
    body, response = json.loads(request_bytes), json.loads(response_bytes)
    actor = binding["acting"]
    artifact = Path(actor["artifact_root"]).resolve()
    source.require(artifact.is_relative_to(source.LAB / "experiments")
        and source.load(actor["owner_path"]) == actor["original_service_owner"], "Root-bound trace actor owner changed")
    manifest = source.load(artifact / "manifest.json")
    admission = source.load(artifact / "parent_admission_v1.json")
    source.require(admission["root_authorized_once"] is True
        and admission["manifest_sha256"] == source.sha(artifact / "manifest.json")
        and source.sha(artifact / "server_config.json") == actor["server_config_sha256"], "Actual actor admission/configuration differs")
    for path in (bridge.PROTOCOL, bridge.SAMPLER, bridge.TRACE):
        source.require(manifest["source_sha256"].get(str(path.relative_to(source.ROOT))) == source.sha(path),
            "Native unmodified trace/current-score source pin changed")
    external = response["id"] + "-0"
    terminals = [(path, source.load(path)) for path in (artifact / "capture").glob("terminal-*.json")
        if source.load(path).get("request_id") == external]
    source.require(len(terminals) == 1, "One actual completion-index0 native terminal required")
    terminal_path, terminal = terminals[0]
    native = terminal["native_request_id"]
    source.require(terminal["generated_token_ids"] == case["generated"]
        and terminal["finish_reason"] in ("stop", "length"), "Complete clean native trace terminal required")
    digest = hashlib.sha256(native.encode()).hexdigest()
    last = next(worker for worker in actor["workers"] if worker["pp_rank"] == 2)
    worker_paths = list((artifact / "capture").glob(f'trace-worker-{last["pid"]}-{digest[:24]}-*.json'))
    raw_paths = list((artifact / "capture").glob(f'trace-raw-{last["pid"]}-{digest[:24]}-*.json'))
    workers = sorted([source.load(path) for path in worker_paths], key=lambda row: row["position"])
    raw = sorted([source.load(path) for path in raw_paths], key=lambda row: row["position"])
    current = verify_density_rows(case, body, response, workers, raw)
    source.require(all(row["pid"] == last["pid"] and row["native_request_id"] == native for row in workers + raw),
        "Actual PP-last trace worker identity differs")
    raw_by_name = {path.name: path for path in raw_paths}
    for worker in workers:
        path = raw_by_name[worker["raw_current_score_receipt"]]
        source.require(source.sha(path) == worker["raw_current_score_receipt_sha256"], "Committed/raw trace receipt link changed")
    prompt_sha = hashlib.sha256(json.dumps(case["prompt"], separators=(",", ":")).encode()).hexdigest()
    proof = source.checkpoint_gate(binding["current_checkpoint_full_hash_and_identity"])
    links = []
    source.require(len(actor["workers"]) == 3 and sorted(worker["pp_rank"] for worker in actor["workers"]) == [0, 1, 2],
        "All three bound PP workers required")
    for worker in actor["workers"]:
        rank, pid = worker["pp_rank"], worker["pid"]
        paths = [artifact / "resident" / name for name in (
            f"resident-pp{rank}-{pid}.json", f"request-pp{rank}-{pid}-{digest}.json", f"post-request-pp{rank}-{pid}-{digest}.json")]
        r, a, b = [source.load(path) for path in paths]
        common = {"pid": pid, "pp_rank": rank, "policy_version": "base", "loaded_lora_adapter_ids": [],
            "invocation_id": actor["original_service_owner"]["invocation_id"]}
        identity = proof["current_file_identity"]
        checkpoint = r["checkpoint"]
        source.require(all(value.get(key) == expected for value in (r, a, b) for key, expected in common.items())
            and a["native_request_id"] == b["native_request_id"] == native and a["lora_request"] is None
            and a["prompt_sha256"] == prompt_sha and a["prompt_token_count"] == len(case["prompt"])
            and a["resident_receipt_sha256"] == b["resident_receipt_sha256"] == source.sha(paths[0])
            and b["request_receipt_sha256"] == source.sha(paths[1]) and b["selected_base_identity_unchanged"] is True
            and (checkpoint["device"], checkpoint["inode"], checkpoint["size_bytes"], checkpoint["mtime_ns"])
                == tuple(identity[key] for key in ("device", "inode", "size", "mtime_ns"))
            and checkpoint["recorded_full_sha256"] == proof["sha256"], "All3PP original P/current base-zero-LoRA trace join differs")
        links.append({"pp_rank": rank, "receipts": [{"path": str(path), "sha256": source.sha(path)} for path in paths]})
    return {"current_native_logprobs": current, "action_positions": case["action_positions"],
        "response_id": response["id"], "forced_sampling_logprobs_used_as_current": False,
        "strict_current_native_vs_behavior": source.parity(current, case["server_scores"]),
        "forced_replay_sampling_logprobs": [0] * len(current), "forced_replay_values_used_as_current_policy_density": False,
        "original_behavior_scores_replaced": False, "raw_current_native_logits_unchanged_during_forcing": True,
        "native_terminal": {"path": str(terminal_path), "sha256": source.sha(terminal_path)},
        "trace_worker_receipts": [{"path": str(path), "sha256": source.sha(path)} for path in worker_paths],
        "trace_raw_current_receipts": [{"path": str(path), "sha256": source.sha(path)} for path in raw_paths],
        "all3PP_base_zero_LoRA_receipts": links, "full_resident_weights_byte_equivalence_claim": False}


def run(path, output):
    binding = source.load(path)
    source.require(binding.get("root_authorized_once") is True and binding["request_count"] == 1
        and binding["hard_timeout_seconds"] == 600 and binding["optimizer_admission"] is False,
        "Root-admitted one-request caller required")
    for relative, expected in binding["source_sha256"].items():
        source.require(source.sha(source.ROOT / relative) == expected, "Caller source changed: " + relative)
    case = source.load(source.selected.CONFIG)["cases"][0]
    output = Path(output).resolve()
    source.require(output.is_relative_to(Path(path).resolve().parent) and not output.exists(), "Fresh trace caller output required")
    output.mkdir(mode=0o700)
    result = {"kind": "actual_native_autoregressive_trace_current_density_v1", "status": "started",
        "request_count": 0, "optimizer_admission": False, "whole_K6_training_admission": False,
        "original_behavior_scores_immutable": case["server_scores"], "manifest_sha256": source.sha(path)}
    started = time.monotonic()
    previous = signal.signal(signal.SIGALRM, lambda *_args: (_ for _ in ()).throw(TimeoutError("Hard600 trace caller bound")))
    signal.alarm(600)
    try:
        gate = FunctionType(source.service_gate.__code__, {**source.__dict__, "ACTOR": bridge.OUT,
            "UNIT": bridge.UNIT, "BASE_URL": "http://127.0.0.1:8033/v1"})
        gate(binding)
        source.require("--enable-trace-replay" in source.load(bridge.OUT / "server_config.json")["argv"],
            "Native built-in trace replay must be enabled")
        body = bridge.request_body(case)
        encoded = json.dumps(body, separators=(",", ":")).encode()
        endpoint = binding["acting"]["base_url"] + "/completions"
        source.require(endpoint == "http://127.0.0.1:8033/v1/completions", "Exact root-owned trace endpoint required")
        request = Request(endpoint, encoded, {"Content-Type": "application/json"})
        try:
            with build_opener(source.NoRedirect).open(request, timeout=500) as stream:
                raw, status = stream.read(8 * 1024 * 1024 + 1), stream.status
        except HTTPError as error:
            raw, status = error.read(8 * 1024 * 1024 + 1), error.code
        source.require(len(raw) <= 8 * 1024 * 1024, "Trace HTTP size bound exceeded")
        capture = output / "actual_HTTP.json"
        source.save(capture, {"http_status": status, "endpoint": endpoint,
            "request_body_utf8": encoded.decode(), "response_body_utf8": raw.decode(),
            "request_body_sha256": hashlib.sha256(encoded).hexdigest(), "response_body_sha256": hashlib.sha256(raw).hexdigest()})
        result["request_count"] = 1
        result.update(status="complete_native_autoregressive_CURRENT_density_trace", verified=verify_call(binding, case,
            {"path": str(capture), "sha256": source.sha(capture)}))
        gate(binding)
    except BaseException:
        result.update(status="failed_preserved", error=traceback.format_exc(limit=20))
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
        result["elapsed_seconds"] = time.monotonic() - started
        source.save(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    value = run(args.manifest, args.output_dir)
    print(json.dumps({"status": value["status"], "request_count": value["request_count"],
        "parity": value["verified"]["strict_current_native_vs_behavior"]}))
