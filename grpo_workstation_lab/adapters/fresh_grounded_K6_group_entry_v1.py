"""Six fresh attempts, with at most two bounded independent Docker environments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import FunctionType

import fresh_grounded_K6_common_v1 as c
import grounded_summary_compaction_v2 as grounded
import grounded_summary_compaction_v1 as grounded_source
import summary_fidelity_API_projection_v2 as projection
import prepare_qat_rollouts as frozen_prepare
from group_rollout_real5_v1 import run_bounded
from real5_cleanup_v1 import AttemptDockerCleanup
from real5_matched_cast_group_entry_v1 import owner_gate
import launch_postupdate27_parallel_parent_v1 as parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def agent_case(row, raw, index, segment, call, join):
    return {"episode_segment_index": index, "rollout_index": row["attempt_index"],
        "seed": row["seed"], "rollout_id": raw["rollout_id"],
        "resum_segment_index": segment["resum_segment_index"],
        "prompt": call["prompt_token_ids"], "generated": call["completion_token_ids"],
        "server_scores": call["selected_logprobs"],
        "action_positions": list(range(len(call["prompt_token_ids"]), len(segment["input_ids"]))),
        "native_join": join}


def validate_episode(row, run, manifest):
    binding, policy = manifest["binding"], manifest["binding"]["policy"]
    raw = c.load(run / "result.json")
    expected = {"status": "complete", "instance_id": row["instance_id"], "model": c.MODEL,
        "policy_base": c.MODEL, "policy_version": policy["version"], "served_model_alias": policy["alias"],
        "summary_model_alias": c.MODEL, "context_window": 32768, "max_output_tokens_per_call": 2048,
        "max_steps": 60, "tool_timeout_seconds": 60, "capture_training_data": True,
        "harness": "mini-swe-agent", "history_mode": "summary", "compaction_threshold": 24576,
        "summary_max_tokens": 2048, "server_config_sha256": binding["acting"]["server_config_sha256"],
        "sampling": {"temperature": 1.0, "top_p": 1.0, "seed": row["seed"]}}
    c.require(all(raw.get(key) == value for key, value in expected.items()), "Actual episode controls changed")
    c.require(type(raw.get("verification", {}).get("resolved")) is bool
        and all(raw.get(key) for key in ("snapshot_head", "base_commit", "grader_version", "grader_image_id")),
        "Independent snapshot and grader provenance required")
    c.require(raw["policy_checkpoint"] == policy["checkpoint"], "Root-bound actor checkpoint changed")
    c.require(c.sha(run / "server_config.json") == binding["acting"]["server_config_sha256"],
              "Archived server configuration changed")
    calls = c.rows(run / "actual_http_calls.jsonl")
    learning = c.rows(run / "training_calls.jsonl")
    agents = [call for call in calls if call["request_kind"] == "agent"]
    c.require(len(learning) == len(agents) == raw["model_calls"] > 0, "Every actual acting call must be captured")
    joins, requests = [], set()
    for call in calls:
        c.require(call.get("origin") == "actual_loopback_HTTP" and call.get("http_status") == 200
            and call.get("request_kind") in ("agent", "frozen_compactor"), "Clean classified actual HTTP required")
        for kind in ("request", "response"):
            c.require(digest(call[kind + "_body_utf8"].encode()) == call[kind + "_body_sha256"],
                      "Raw transport bytes changed")
        body, response = json.loads(call["request_body_utf8"]), json.loads(call["response_body_utf8"])
        name = "acting" if call["request_kind"] == "agent" else "summary"
        c.require(body["model"] == (policy["alias"] if name == "acting" else c.MODEL)
            and body["seed"] == row["seed"] and body["max_tokens"] <= 2048
            and call["proxy_upstream_endpoint"] == binding[name]["base_url"], "Actual endpoint/model/seed changed")
        prompt, output = response["prompt_token_ids"], response["choices"][0]["token_ids"]
        c.require(len(prompt) + len(output) + 256 <= 32768 and response["id"] not in requests,
                  "Actual combined token ceiling or request identity changed")
        requests.add(response["id"])
        if name == "acting":
            joined = c.native_join(binding, body, response)
            joins.append({"request_id": response["id"], "native_request_id": joined["native"]["native_request_id"],
                "native_terminal_sha256": joined["native_terminal_sha256"], "all_pp": joined["all_pp"],
                "raw_request_sha256": call["request_body_sha256"], "raw_response_sha256": call["response_body_sha256"],
                "all_generated_token_ids_and_behavior_scores_joined": True})
        else:
            c.require(call.get("transport_kind") == "root_owned_external_compactor_direct_loopback",
                      "External frozen compactor owner proof required")
    for call, http in zip(learning, agents):
        response = json.loads(http["response_body_utf8"])
        scores = [item["logprob"] for item in response["choices"][0]["logprobs"]["content"]]
        c.require(call.get("training_eligible") is True and call["selected_logprobs"] == scores
            and call["completion_token_ids"] == response["choices"][0]["token_ids"]
            and call["prompt_token_ids"] == response["prompt_token_ids"]
            and call["policy_version"] == policy["version"] and call["served_model"] == policy["alias"]
            and call["task_id"] == row["instance_id"] and call["rollout_id"] == raw["rollout_id"]
            and call["checkpoint_id"] == raw["policy_checkpoint"]
            and all(type(value) in (int, float) and math.isfinite(value) for value in scores),
            "Training actions must retain the exact native-joined behavior density")
    trajectory = c.load(run / "trajectory.json")
    visible, projected = projection.validate_projection_receipts(run, trajectory)
    requests_context = c.rows(run / "context_requests.jsonl")
    events = c.rows(run / "context_events.jsonl")
    receipts = c.rows(run / grounded.RECEIPTS)
    committed = [event for event in events if event.get("event") == "compaction"]
    for event in committed:
        catalog, required = grounded.evidence_catalog(visible[2:event["source_end"]])
        selected = grounded.decode_memory(event["summary"], catalog)
        c.require(required <= selected, "Committed memory dropped protected real evidence")
        matching = [receipt for receipt in receipts if receipt["memory_sha256"] == digest(event["summary"].encode())]
        c.require(matching and all(receipt["rendered_memory_max_tokens"] == 8192
            and receipt["proposal_max_tokens"] == 2048 and receipt["free_factual_prose_accepted"] is False
            for receipt in matching), "Grounded memory/proposal bounds differ")
    for request in requests_context:
        c.require(request["task_id"] == row["instance_id"] and request["rollout_id"] == raw["rollout_id"]
            and request["policy_base"] == c.MODEL and request["policy_precision"] == "quantized",
            "Every context request must belong to this task rollout and frozen base")
        if request["request_kind"] == "agent":
            c.require(request["policy_version"] == policy["version"]
                and request["checkpoint_id"] == raw["policy_checkpoint"], "Acting context identity changed")
    chunk_check = FunctionType(frozen_prepare._check_chunk_request.__code__,
        {**frozen_prepare.__dict__, "SUMMARY_SYSTEM": grounded_source.SYSTEM,
         "SUMMARY_RETRY_INSTRUCTION": grounded_source.RETRY})
    prepare = FunctionType(frozen_prepare.segments_from_capture.__code__,
        {**frozen_prepare.__dict__, "_check_chunk_request": chunk_check})
    details = {}
    # Current policy identities are checked above; the inherited helper's task
    # guard assumes base-only collection. Its chronology/action checks remain.
    segments = prepare(requests_context, learning, events, raw["policy_checkpoint"],
        summary_checkpoint=raw["model_revision"], input_cap=32768, output_cap=2048,
        context=32768, detail_out=details, trajectory_messages=visible)
    c.require(len(segments) == len(learning), "Complete actual call coverage required")
    cases = [agent_case(row, raw, index, segment, call, join)
             for index, (segment, call, join) in enumerate(zip(segments, learning, joins))]
    source_files = ["result.json", "trajectory.json", "actual_http_calls.jsonl", "training_calls.jsonl",
                    "context_requests.jsonl", "actual_tokenizer_calls_v2.jsonl", "server_config.json"]
    source_files += [name for name in ("context_events.jsonl", grounded.RECEIPTS,
        projection.RECEIPTS, "frozen_compactor_raw_calls.jsonl") if (run / name).exists()]
    return {"status": "complete", "rollout_index": row["attempt_index"], "seed": row["seed"],
        "rollout_id": raw["rollout_id"], "resolved": raw["verification"]["resolved"],
        "reward": int(raw["verification"]["resolved"]), "all_agent_calls": len(cases),
        "all_agent_actions": sum(len(case["generated"]) for case in cases),
        "grader_version": raw["grader_version"], "grader_image_id": raw["grader_image_id"],
        "snapshot_identity": [raw["snapshot_head"], raw["base_commit"]],
        "policy_checkpoint": raw["policy_checkpoint"], "actual_compactions": len(committed),
        "original_terminal_receipt": {"path": str(run / "result.json"), "sha256": c.sha(run / "result.json"),
            "runner_status": raw["status"], "failure_counted": not raw["verification"]["resolved"]},
        "legacy_development_exposure_preserved": manifest["legacy_development_exposure_preserved"],
        "source_projection_proof": projected, "grounded_protected_evidence_retained": True,
        "raw_source_sha256": {str(run / name): c.sha(run / name) for name in source_files},
        "all_agent_cases": cases, "request_ids": sorted(requests)}


def run_attempt(row, manifest, deadline):
    run = Path(row["output_directory"])
    run.mkdir(mode=0o700)
    started = time.monotonic()
    result = {"status": "error", "rollout_index": row["attempt_index"], "seed": row["seed"],
              "output_directory": str(run), "failure_counted": True}
    try:
        remaining = deadline - started
        c.require(remaining >= manifest["episode_timeout_seconds"] + 120,
                  "Insufficient group budget for one complete attempt")
        for name in ("acting", "summary"):
            c.service_gate(manifest["binding"], name)
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "GRPO_LAB_BOUNDED_DOCKER": "1", "GRPO_LAB_EXACT_CONTEXT": "1",
            "GRPO_LAB_K6_EXPECTED_BASE_URL": manifest["binding"]["acting"]["base_url"],
            "GRPO_LAB_GROUNDED_K6_MANIFEST": str(Path(manifest["resource_request"]["artifact_root"]) / "manifest.json")}
        code = run_bounded(row["argv"], run, manifest["episode_timeout_seconds"], environment)
        c.require(code == 0, "Actual attempt failed; inspect controller.log")
        for name in ("acting", "summary"):
            c.service_gate(manifest["binding"], name)
        result.update(validate_episode(row, run, manifest), output_directory=str(run))
        result["failure_counted"] = not result["resolved"]
    except Exception as error:
        result.update(status="timeout" if isinstance(error, TimeoutError) else "error",
                      error_type=type(error).__name__, error=str(error), raw_artifacts_preserved=True)
    finally:
        cleanup = AttemptDockerCleanup()(run)
        parent.p.create(run / "parent_owned_Docker_cleanup_v1.json", cleanup)
        c.require(cleanup["reconciled"] is True, "Root must reconcile owned Docker cleanup")
        result.update(Docker_cleanup_verified=True, actual_wall_seconds=time.monotonic() - started)
        parent.p.create(run / "collection_attempt_result_v1.json", {key: value for key, value in result.items()
                        if key != "all_agent_cases"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    path = parser.parse_args().manifest.resolve()
    manifest = c.load(path)
    FunctionType(owner_gate.__code__, {**owner_gate.__globals__, "UNIT": manifest["unit"]})(path.parent)
    parent.parent.verify_pins(manifest["source_sha256"])
    c.validate_binding(manifest["binding"])
    c.train_task(manifest["instance_id"])
    bounds = c.load(path.parent / "parent_episode_effective_bounds_v1.json")
    c.require(bounds["process_MemoryMax_bytes"] == 4294967296
        and bounds["Docker_memory_limit_bytes"] == 8589934592, "Actual bounded controller/Docker required")
    (path.parent / "group").mkdir(mode=0o700)
    started = time.monotonic()
    deadline = started + manifest["resource_request"]["timeout_seconds"] - 120
    with ThreadPoolExecutor(max_workers=manifest["parallel_attempts"]) as pool:
        results = list(pool.map(lambda row: run_attempt(row, manifest, deadline), manifest["episodes"]))
    complete = all(result["status"] == "complete" for result in results)
    if complete:
        c.require(len({result["rollout_id"] for result in results}) == 6
            and len({tuple(result["snapshot_identity"]) for result in results}) == 1
            and len({(result["grader_version"], result["grader_image_id"]) for result in results}) == 1,
            "Six independent rollouts must share the unchanged snapshot/grader")
        ids = [request for result in results for request in result["request_ids"]]
        c.require(len(ids) == len(set(ids)), "Actual request ID reused across attempts")
        cases = [case for result in results for case in result.pop("all_agent_cases")]
        for index, case in enumerate(cases):
            case["segment_index"] = index
        checkpoint = results[0]["policy_checkpoint"]
        c.require(all(result["policy_checkpoint"] == checkpoint for result in results), "Policy checkpoint changed")
        group = {"synthetic": False, "partition": "train", "validation_only": False, "planned_rollouts": 6,
            "instance_id": manifest["instance_id"], "policy_version": manifest["binding"]["policy"]["version"],
            "checkpoint_id": checkpoint, "total_raw_agent_calls": len(cases),
            "total_raw_agent_actions": sum(result["all_agent_actions"] for result in results),
            "episodes": results, "all_agent_cases": cases, "manifest_sha256": c.sha(path)}
        group["legacy_development_exposure_preserved"] = manifest["legacy_development_exposure_preserved"]
        group_path = path.parent / "complete_group_binding_v1.json"
        parent.p.create(group_path, group)
        from resum_grpo_training_v1 import records_from_binding
        records = records_from_binding(group, manifest["source_model_sha256"])
        prepared = path.parent / "prepared_rollouts.json"
        parent.p.create(prepared, records)
        direct = {str(path): c.sha(path), **{source: value for result in results for source, value in result["raw_source_sha256"].items()}}
        direct[str(Path(__file__))] = c.sha(Path(__file__))
        parent.p.create(path.parent / "preparation_proof.json", {"schema_version": 1,
            "kind": "resum_grpo_training_preparation_v1", "source_model_sha256": manifest["source_model_sha256"],
            "output_sha256": c.sha(prepared), "evaluation_contract_sha256": c.sha(c.LAB / "configs/evaluation_contract_v2.json"),
            "learner_compatible": True, "bound_source_graph_verified_once": True,
            "all_six_original_attempts_still_denominator": True,
            "complete_group_binding": {"path": str(group_path), "sha256": c.sha(group_path)},
            "direct_source_sha256": direct, "optimizer_admission": False})
    result = {"kind": "fresh_grounded_TRAIN_K6_collection_v1", "status": "complete_capture" if complete else "incomplete_capture",
        "iteration": manifest["iteration"], "task_number": manifest["task_number"], "instance_id": manifest["instance_id"],
        "episodes": results, "planned_attempts": 6, "terminal_attempts": len(results), "retry_count": 0,
        "actual_compactions": sum(episode.get("actual_compactions", 0) for episode in results),
        "failure_attempts_including_unresolved": sum(episode["failure_counted"] for episode in results),
        "wall_seconds": time.monotonic() - started, "optimizer_admission": False,
        "strict_all_action_learner_density_gate": "pending_actual_replay"}
    parent.p.create(path.parent / "result.json", result)
    print(json.dumps({key: result[key] for key in ("status", "planned_attempts", "terminal_attempts", "actual_compactions")}), flush=True)


if __name__ == "__main__":
    main()
