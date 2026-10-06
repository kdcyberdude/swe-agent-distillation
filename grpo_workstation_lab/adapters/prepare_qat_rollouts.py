"""Admit immutable K=6 QAT run directories into provenance-bound GRPO JSON."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

from group_rollout import ROOT, LAB, MODEL, SPLIT, jsonl, sha256, snapshot_head, task_metadata, validate_episode

sys.path.insert(0, str(ROOT / "benchmarks"))
import resum_training as resum
from resum_context import SUMMARY_RETRY_INSTRUCTION, SUMMARY_SYSTEM


def checked_child(group_dir: Path, value: str, index: int, seed: int) -> Path:
    expected = (group_dir / f"attempt_{index:02d}_seed_{seed}").resolve()
    if Path(value).resolve() != expected or not expected.is_dir():
        raise ValueError(f"Attempt {index} has swapped or missing run directory")
    return expected


def _check_chunk_request(request: dict, *, task_id: str | None, rollout_id: str | None,
                         summary_checkpoint: str, context: int,
                         original_task: str, previous_summary: str) -> None:
    if request.get("policy_version") != "frozen_base" or request.get("checkpoint_id") != summary_checkpoint:
        raise ValueError("Mixed or trainable summary policy")
    if (request.get("kind") != "summary_chunk" or
            not isinstance(request.get("source_begin"), int) or
            not isinstance(request.get("source_end"), int) or
            request["source_end"] <= request["source_begin"] or
            not isinstance(request.get("source_chars"), int) or request["source_chars"] < 1):
        raise ValueError("Summary chunk source bounds or kind differ")
    if task_id is not None and (request.get("task_id") != task_id or
                                request.get("rollout_id") != rollout_id or
                                request.get("policy_base") != MODEL or
                                request.get("policy_precision") != "quantized" or
                                request.get("served_model") != MODEL):
        raise ValueError("Frozen compactor task/model identity differs")
    ids = request.get("input_token_ids")
    count, max_tokens = request.get("input_tokens"), request.get("max_tokens")
    if (not isinstance(ids, list) or any(not isinstance(token, int) or token < 0 for token in ids)
            or count != len(ids) or not isinstance(count, int) or count < 1 or count > 32768
            or not isinstance(max_tokens, int) or max_tokens < 1 or max_tokens > 32768
            or count + max_tokens > context):
        raise ValueError("Summary chunk exact token capture or ceiling differs")
    text = request.get("chunk_text")
    if (not isinstance(text, str) or not text or
            hashlib.sha256(text.encode()).hexdigest() != request.get("chunk_sha256") or
            not isinstance(request.get("chunk_start"), int) or
            not isinstance(request.get("chunk_end"), int) or
            request["chunk_end"] - request["chunk_start"] != len(text)):
        raise ValueError("Summary chunk text/hash/offset differs")
    messages = request.get("messages")
    attempt = request.get("attempt")
    user_content = ("Original task:\n" + original_task +
                    "\n\nPrevious summary:\n" + previous_summary +
                    f"\n\nOrdered source JSON chunk {request.get('chunk_index')}, characters " +
                    f"{request.get('chunk_start')}:{request.get('chunk_end')} " +
                    f"of {request.get('source_chars')}, SHA256 {request.get('source_sha256')}. " +
                    "Preserve failed commands, edits, test results, IDs, and unresolved work. " +
                    "Continue the same summary.\n" + text)
    if (attempt not in (1, 2) or not isinstance(messages, list) or len(messages) != attempt + 1 or
            messages[0] != {"role": "system", "content": SUMMARY_SYSTEM} or
            messages[1] != {"role": "user", "content": user_content} or
            (attempt == 2 and messages[2] != {"role": "user", "content": SUMMARY_RETRY_INSTRUCTION})):
        raise ValueError("Summary chunk prompt or retry instruction differs")


def _finish_incremental(pending: dict, events: list[dict], event_index: int,
                        trajectory_messages: list[dict] | None) -> tuple[dict, int]:
    if not pending["chunks"] or event_index >= len(events):
        raise ValueError("Pending incremental compaction has no final commit")
    commit = events[event_index]
    if commit.get("event") != "compaction" or commit.get("mode") != "incremental":
        raise ValueError("Pending incremental compaction has no final commit")
    payload = "".join(chunk["chunk_text"] for chunk in pending["chunks"])
    digest = hashlib.sha256(payload.encode()).hexdigest()
    first = pending["chunks"][0]
    last = pending["chunks"][-1]
    if (first["chunk_start"] != 0 or last["chunk_end"] != len(payload) or
            digest != first["source_sha256"] or len(payload) != first["source_chars"] or
            any(commit.get(key) != value for key, value in {
                "source_begin": first["source_begin"], "source_end": first["source_end"],
                "source_sha256": digest, "source_chars": len(payload),
                "chunks": len(pending["chunks"]), "input_tokens": pending["input_tokens"],
                "output_tokens": pending["output_tokens"], "summary": pending["summary"]}.items())):
        raise ValueError("Incremental compaction source coverage or final commit differs")
    if (not isinstance(commit.get("seconds"), (float, int)) or
            not math.isfinite(commit["seconds"]) or commit["seconds"] < pending["chunk_seconds"]):
        raise ValueError("Incremental compaction duration is incomplete")
    try:
        source = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise ValueError("Incremental source JSON is truncated") from exc
    if (not isinstance(source, list) or len(source) != first["source_end"] - first["source_begin"] or
            [row.get("source_message_index") for row in source] !=
            list(range(first["source_begin"], first["source_end"])) or
            any(not isinstance(row.get("message"), dict) for row in source)):
        raise ValueError("Incremental source message indices are incomplete or reordered")
    if trajectory_messages is not None and (first["source_end"] > len(trajectory_messages) or
            any(row["message"] != trajectory_messages[row["source_message_index"]] for row in source)):
        raise ValueError("Incremental source differs from original trajectory messages")
    trace = {"source_begin": first["source_begin"], "source_end": first["source_end"],
             "source_sha256": digest, "source_chars": len(payload),
             "chunk_count": len(pending["chunks"]), "retry_count": pending["retry_count"],
             "input_tokens": pending["input_tokens"], "output_tokens": pending["output_tokens"],
             "seconds": commit["seconds"], "chunk_seconds": pending["chunk_seconds"],
             "summary_sha256": hashlib.sha256(
                 pending["summary"].encode()).hexdigest()}
    return trace, event_index + 1


def segments_from_capture(requests: list[dict], calls: list[dict], events: list[dict],
                          checkpoint: str, *, task_id: str | None = None,
                          rollout_id: str | None = None,
                          summary_checkpoint: str | None = None,
                          input_cap: int = 30720, output_cap: int = 2048,
                          context: int = 32768,
                          detail_out: dict | None = None,
                          trajectory_messages: list[dict] | None = None) -> list[dict]:
    accepted = agent_index = 0
    segments = []
    summary_checkpoint = summary_checkpoint or checkpoint
    incremental = any(r.get("request_kind") in ("summary_chunk", "summary_chunk_rejected")
                      for r in requests)
    if incremental and any(r.get("request_kind") in ("summary", "summary_rejected")
                           for r in requests):
        raise ValueError("Mixed incremental and legacy summary modes")
    if incremental and (not isinstance(trajectory_messages, list) or len(trajectory_messages) < 2):
        raise ValueError("Incremental compaction requires original trajectory")
    original_task = str(trajectory_messages[1].get("content", "")) if incremental else ""
    event_index = 0
    pending = None
    compactions = []
    source_cursor = 2
    committed_summary = ""
    awaiting_actor = None
    for request in requests:
        kind = request.get("request_kind")
        if kind in ("summary_chunk", "summary_chunk_rejected"):
            if pending is not None and request.get("chunk_index") == 0 and pending["chunks"]:
                trace, event_index = _finish_incremental(pending, events, event_index, trajectory_messages)
                compactions.append(trace)
                accepted += 1
                source_cursor = trace["source_end"]
                committed_summary = pending["summary"]
                awaiting_actor = trace["source_end"]
                pending = None
            if not incremental or event_index >= len(events):
                raise ValueError("Missing summary chunk event")
            _check_chunk_request(request, task_id=task_id, rollout_id=rollout_id,
                                 summary_checkpoint=summary_checkpoint, context=context,
                                 original_task=original_task,
                                 previous_summary=pending["summary"] if pending and pending["chunks"] else committed_summary)
            if request.get("segment_index") != agent_index:
                raise ValueError("Summary chunk is not between original agent calls")
            if pending is None:
                if awaiting_actor is not None or request.get("source_begin") != source_cursor:
                    raise ValueError("Incremental source cursor or actor continuity differs")
                pending = {"chunks": [], "retry_count": 0, "input_tokens": 0,
                           "output_tokens": 0, "chunk_seconds": 0.0,
                           "summary": None, "last_rejected": None}
            index = len(pending["chunks"])
            if index >= 128:
                raise ValueError("Incremental summary exceeded 128 chunks")
            start = pending["chunks"][-1]["chunk_end"] if index else 0
            expected_attempt = 2 if pending["last_rejected"] is not None else 1
            if (request.get("chunk_index") != index or request.get("chunk_start") != start or
                    request.get("attempt") != expected_attempt or
                    request.get("chunk_id") !=
                    f"{request.get('rollout_id')}/source_{request.get('source_begin')}_{request.get('source_end')}/chunk_{index}"):
                raise ValueError("Missing or reordered incremental summary chunk")
            if index:
                first = pending["chunks"][0]
                if any(request.get(key) != first[key] for key in
                       ("source_begin", "source_end", "source_sha256", "source_chars")):
                    raise ValueError("Mixed incremental summary source")
            if pending["last_rejected"] is not None:
                previous = pending["last_rejected"]
                if any(request.get(key) != previous[key] for key in
                       ("chunk_id", "chunk_sha256", "chunk_text", "chunk_start", "chunk_end")):
                    raise ValueError("Summary retry changed its source chunk")
            event = events[event_index]
            event_index += 1
            expected_event = "summary_chunk_accepted" if kind == "summary_chunk" else "summary_chunk_rejected"
            if (event.get("event") != expected_event or event.get("chunk_id") != request["chunk_id"] or
                    event.get("input_tokens") != request["input_tokens"] or
                    not isinstance(event.get("output_tokens"), int) or event["output_tokens"] < 0 or
                    event["output_tokens"] > request["max_tokens"] or
                    not isinstance(event.get("seconds"), (float, int)) or
                    not math.isfinite(event["seconds"]) or event["seconds"] < 0):
                raise ValueError("Summary chunk event/usage differs")
            pending["input_tokens"] += event["input_tokens"]
            pending["output_tokens"] += event["output_tokens"]
            pending["chunk_seconds"] += event["seconds"]
            if kind == "summary_chunk_rejected":
                if event.get("attempt") != expected_attempt or expected_attempt != 1:
                    raise ValueError("Summary chunk retry chronology differs")
                pending["retry_count"] += 1
                pending["last_rejected"] = request
                continue
            if (event.get("chunk_index") != index or event.get("chunk_start") != start or
                    event.get("chunk_end") != request["chunk_end"] or
                    event.get("chunk_sha256") != request["chunk_sha256"] or
                    event.get("source_sha256") != request["source_sha256"] or
                    event.get("attempts") != expected_attempt or
                    not isinstance(event.get("summary"), str) or not event["summary"].strip()):
                raise ValueError("Accepted summary chunk event differs")
            pending["chunks"].append(request)
            pending["summary"] = event["summary"]
            pending["last_rejected"] = None
            continue
        if pending is not None:
            if pending["last_rejected"] is not None:
                raise ValueError("Pending failed summary chunk before next request")
            trace, event_index = _finish_incremental(pending, events, event_index, trajectory_messages)
            compactions.append(trace)
            accepted += 1
            source_cursor = trace["source_end"]
            committed_summary = pending["summary"]
            awaiting_actor = trace["source_end"]
            pending = None
        if kind == "summary_rejected":
            if incremental:
                if event_index >= len(events) or events[event_index].get("event") != "summary_rejected":
                    raise ValueError("Legacy summary rejection event missing")
                event_index += 1
            continue
        if kind == "summary":
            if request.get("checkpoint_id") != checkpoint:
                raise ValueError("Frozen summary checkpoint differs")
            if task_id is not None and (request.get("task_id") != task_id or
                                        request.get("rollout_id") != rollout_id):
                raise ValueError("Summary task or rollout identity differs")
            if incremental:
                if event_index >= len(events) or events[event_index].get("event") != "compaction" or events[event_index].get("mode") == "incremental":
                    raise ValueError("Legacy summary final commit missing")
                event_index += 1
            accepted += 1
            continue
        if kind != "agent" or agent_index >= len(calls):
            raise ValueError("Unrecognized or extra context request")
        if awaiting_actor is not None:
            messages = request.get("messages")
            summary_copy = {"role": "user", "content":
                            "Progress summary from prior interactions:\n" + committed_summary}
            if (request.get("full_message_count") != awaiting_actor or
                    not isinstance(messages, list) or len(messages) != 3 or
                    messages[2] != summary_copy or
                    messages[:2] != trajectory_messages[:2]):
                raise ValueError("Committed summary or source does not reach next actor prompt")
            awaiting_actor = None
        call = calls[agent_index]
        if request.get("segment_index") != agent_index or call["segment_index"] != agent_index:
            raise ValueError("Non-monotonic agent call")
        if task_id is not None and any(request.get(key) != value or call.get(key) != value
                                       for key, value in {"task_id": task_id, "rollout_id": rollout_id,
                                                          "policy_version": "base", "policy_base": MODEL,
                                                          "policy_precision": "quantized", "checkpoint_id": checkpoint}.items()):
            raise ValueError("Call/request policy or task identity differs")
        if task_id is not None and (request.get("temperature") != 1 or request.get("top_p") != 1 or
                                    call.get("sampling", {}).get("top_k") != 0):
            raise ValueError("Call/request sampler differs")
        prompt, completion, probs = (call[k] for k in
                                     ("prompt_token_ids", "completion_token_ids", "selected_logprobs"))
        if prompt != request.get("input_token_ids") or len(completion) != len(probs):
            raise ValueError("Prompt or selected-token logprob capture differs")
        if len(prompt) > input_cap or len(completion) > output_cap or len(prompt) + len(completion) > context:
            raise ValueError("Agent call exceeds input/output/combined token ceiling")
        segments.append({"input_ids": prompt + completion,
                         "action_mask": [False] * len(prompt) + [True] * len(completion),
                         "old_logprobs": [None] * len(prompt) + probs,
                         "resum_segment_index": accepted})
        agent_index += 1
    if pending is not None:
        if pending["last_rejected"] is not None:
            raise ValueError("Pending failed summary chunk at episode end")
        trace, event_index = _finish_incremental(pending, events, event_index, trajectory_messages)
        compactions.append(trace)
        accepted += 1
        awaiting_actor = trace["source_end"]
    if awaiting_actor is not None:
        raise ValueError("Committed summary has no next actor prompt")
    if incremental and event_index != len(events):
        raise ValueError("Extra or reordered incremental compaction events")
    if agent_index != len(calls) or accepted != sum(e.get("event") == "compaction" for e in events):
        raise ValueError("Agent calls or accepted summary chronology incomplete")
    if sum(r.get("request_kind") == "summary_rejected" for r in requests) != sum(
            e.get("event") == "summary_rejected" for e in events):
        raise ValueError("Rejected summary chronology incomplete")
    if detail_out is not None:
        detail_out["compactions"] = compactions
        detail_out["compaction_mode"] = "incremental" if incremental else (
            "legacy" if accepted else "none")
    return segments


def collect(group_dir: Path, *, source_sha256: str | None = None) -> tuple[list[dict], dict]:
    group_dir = group_dir.resolve()
    experiment = group_dir.parent
    manifest_path, original_path = experiment / "manifest.json", group_dir / "group.json"
    adjudication_path = group_dir / "readjudication.json"
    manifest, original = (json.loads(p.read_text()) for p in (manifest_path, original_path))
    if manifest.get("id") != experiment.name:
        raise ValueError("Unexpected experiment identity")
    decision = None
    if original.get("status") == "incomplete" and experiment.name == "R0SMOKE":
        decision = json.loads(adjudication_path.read_text())
        if (decision.get("kind") != "read_only_readjudication" or
                decision.get("status") != "complete" or
                decision.get("original_group_sha256") != sha256(original_path)):
            raise ValueError("Original group needs a complete, source-bound read-only re-adjudication")
    elif original.get("status") != "complete":
        raise ValueError("Group must be complete")
    if any(original.get(k) != v for k, v in {"group_size": 6, "retry_limit": 0,
            "bounded_docker": True, "policy_version": "base", "model": MODEL}.items()):
        raise ValueError("Group control contract differs")
    if len(original.get("attempts", [])) != 6 or (decision and len(decision.get("attempts", [])) != 6):
        raise ValueError("Exactly six complete attempts required")
    if original.get("split_sha256") != sha256(SPLIT) or (decision and decision.get("split_sha256") != sha256(SPLIT)):
        raise ValueError("Frozen split changed")
    if manifest.get("source_sha256") != source_sha256:
        raise ValueError("Caller must explicitly bind the declared model SHA256")
    model_path = Path(manifest["model_path"]).resolve()
    if model_path != (ROOT / "models" / MODEL).resolve() or sha256(model_path / "model.safetensors") != source_sha256:
        raise ValueError("Local QAT checkpoint bytes differ")
    task_id = original["task"]["instance_id"]
    if task_id != manifest["task_id"] or original["task"] != task_metadata(task_id):
        raise ValueError("Task metadata changed")
    task_ids = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    if task_ids[original["task_number"] - 1] != task_id or original["task_number"] != manifest["task_number"]:
        raise ValueError("Canonical task number differs")
    frozen = json.loads(SPLIT.read_text())
    if not any(t["instance_id"] == task_id and t["task_number"] == original["task_number"]
               for c in frozen["partitions"]["train"] for t in c["tasks"]):
        raise ValueError("Task is outside frozen training split")
    archive = ROOT / "data/snapshots" / f"{task_id}.tgz"
    head = snapshot_head(archive)
    if (sha256(archive) != original["snapshot_sha256"] or
            (decision and (decision["snapshot_sha256"] != original["snapshot_sha256"] or
                           decision["snapshot_head"] != head)) or
            (original.get("snapshot_head") is not None and original["snapshot_head"] != head)):
        raise ValueError("Snapshot provenance differs")
    server_paths = set()
    for prior in original["attempts"]:
        argv = prior.get("command", [])
        if "--server-config" not in argv:
            raise ValueError("Attempt lacks archived server configuration")
        server_paths.add(Path(argv[argv.index("--server-config") + 1]).resolve())
    if len(server_paths) != 1:
        raise ValueError("Mixed serving configuration paths")
    server_config = server_paths.pop()
    if not server_config.is_relative_to(LAB.resolve()):
        raise ValueError("Serving configuration escaped the lab")
    q0s = server_config.parent
    server = json.loads(server_config.read_text())
    models_response = json.loads((q0s / "models_response.json").read_text())
    if (sha256(server_config) != original["server_config_sha256"] or
            (decision and decision["server_config_sha256"] != original["server_config_sha256"]) or
            Path(server["model_path"]).resolve() != model_path or server["gpus"] != "0,1,5" or
            "--max-lora-rank" not in server["argv"] or
            server["argv"][server["argv"].index("--max-lora-rank") + 1] != "32" or
            models_response["data"][0]["id"] != MODEL or
            Path(models_response["data"][0]["root"]).resolve() != model_path):
        raise ValueError("Serving configuration or archived model identity differs")
    files = [manifest_path, original_path, *( [adjudication_path] if decision else []), SPLIT,
             ROOT / "benchmarks/task_ids.json", ROOT / "data/tasks.jsonl", archive,
             model_path / "config.json", model_path / "model.safetensors", server_config,
             q0s / "models_response.json", q0s / "unit.log",
             LAB / "adapters/group_rollout.py", ROOT / "benchmarks/run_one.py", Path(__file__)]
    records = []
    compactions_by_rollout = {}
    compaction_modes_by_rollout = {}
    grader_ids = set()
    policy_ids = set()
    for i, prior in enumerate(original["attempts"]):
        verdict = decision["attempts"][i] if decision else prior
        seed = original["seed_base"] + i
        if (prior.get("attempt_index") != i or verdict.get("attempt_index") != i or
                prior.get("seed") != seed or verdict.get("seed") != seed or
                prior.get("exit_code") != 0 or verdict.get("status") != "complete"):
            raise ValueError(f"Attempt {i} is missing, retried, or not graded")
        run = checked_child(group_dir, prior["run_dir"], i, seed)
        if Path(verdict["run_dir"]).resolve() != run:
            raise ValueError("Re-adjudicated run directory differs")
        argv = prior["command"]
        opt = lambda k: argv[argv.index(k) + 1]
        args = argparse.Namespace(context=int(opt("--context")), input_cap=original["input_cap"],
                                  output_cap=int(opt("--max-output-tokens")), max_steps=int(opt("--max-steps")),
                                  tool_timeout_seconds=int(opt("--tool-timeout-seconds")))
        fresh = validate_episode(run, task=original["task"], seed=seed, args=args,
                                 snapshot_sha=original["snapshot_sha256"], expected_head=head,
                                 server_sha=original["server_config_sha256"])
        for field in ("resolved", "rollout_id", "snapshot_head", "grader_version", "grader_image_id", "calls"):
            if verdict.get(field) != fresh[field]:
                raise ValueError(f"Attempt {i} re-adjudication differs: {field}")
        result = json.loads((run / "result.json").read_text())
        calls = jsonl(run / "training_calls.jsonl")
        requests = jsonl(run / "context_requests.jsonl")
        events_path = run / "context_events.jsonl"
        events = jsonl(events_path) if events_path.exists() else []
        trajectory = json.loads((run / "trajectory.json").read_text())
        if not isinstance(trajectory.get("messages"), list):
            raise ValueError("Original trajectory messages missing")
        details = {}
        segments = segments_from_capture(requests, calls, events, result["policy_checkpoint"],
                                         task_id=task_id, rollout_id=result["rollout_id"],
                                         summary_checkpoint=result["policy_checkpoint"],
                                         input_cap=original["input_cap"],
                                         output_cap=original["output_cap"],
                                         context=original["context"], detail_out=details,
                                         trajectory_messages=trajectory["messages"])
        compactions_by_rollout[result["rollout_id"]] = details["compactions"]
        compaction_modes_by_rollout[result["rollout_id"]] = details["compaction_mode"]
        grader = (result["grader_version"], result["grader_image_id"])
        grader_ids.add(grader)
        policy_ids.add(result["policy_checkpoint"])
        record = {"task_id": task_id, "rollout_id": result["rollout_id"],
                  "policy_version": "base", "policy_base": MODEL, "policy_precision": "quantized",
                  "policy_checkpoint": result["policy_checkpoint"],
                  "base_checkpoint_sha256": source_sha256,
                  "reward": float(result["verification"]["resolved"]),
                  "reward_source": "grader:" + ":".join(grader), "segments": segments}
        resum.Rollout.from_dict(record)
        records.append(record)
        files.extend(run / name for name in ("result.json", "training_calls.jsonl", "context_requests.jsonl",
                     "server_config.json", "agent.patch", "trajectory.json",
                     "verification_pytest.log", "verification_setup.log"))
        if events_path.exists():
            files.append(events_path)
    if len({r["rollout_id"] for r in records}) != 6 or len(grader_ids) != 1 or len(policy_ids) != 1:
        raise ValueError("Mixed grader/policy or duplicate rollout identity")
    data = {"schema_version": 1, "experiment": experiment.name,
            "group_status": "readjudicated_complete" if decision else "complete",
            "task_id": task_id, "task_number": original["task_number"],
            "source_model_sha256": source_sha256, "policy_checkpoint": next(iter(policy_ids)),
            "grader_version": next(iter(grader_ids))[0], "grader_image_id": next(iter(grader_ids))[1],
            "source_hashes": {str(p.resolve()): sha256(p) for p in files},
            "compactions_by_rollout": compactions_by_rollout,
            "compaction_modes_by_rollout": compaction_modes_by_rollout,
            "reward_variance": sum((r["reward"] - sum(x["reward"] for x in records) / 6) ** 2
                                   for r in records) / 6,
            "objective": {"group_size": 6, "epsilon": 0.2, "kl_coefficient": 0,
                          "reduction": "equal_episode_mean_action_tokens"},
            "learner_compatible": False,
            "remaining_gate": "Archived server identity does not attest loaded weight bytes; require QAT learner/server logprob parity"}
    return records, data


def write(group_dir: Path, records: list[dict], provenance: dict) -> None:
    output = group_dir / "prepared_rollouts.json"
    proof = group_dir / "prepared_rollouts_provenance.json"
    if output.exists() or proof.exists():
        raise FileExistsError("Prepared outputs already exist; use a new experiment ID")
    payload = (json.dumps(records, indent=2) + "\n").encode()
    provenance = {**provenance, "output_sha256": hashlib.sha256(payload).hexdigest()}
    temp_output, temp_proof = output.with_suffix(".json.tmp"), proof.with_suffix(".json.tmp")
    try:
        temp_output.write_bytes(payload)
        temp_proof.write_text(json.dumps(provenance, indent=2) + "\n")
        os.replace(temp_output, output)
        os.replace(temp_proof, proof)
    finally:
        temp_output.unlink(missing_ok=True)
        temp_proof.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-dir", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    records, provenance = collect(args.group_dir, source_sha256=args.source_sha256)
    if not args.check_only:
        write(args.group_dir, records, provenance)
    print(json.dumps({"rollouts": len(records), "rewards": [r["reward"] for r in records],
                      "informative_update": provenance["reward_variance"] > 0,
                      "written": not args.check_only}))


if __name__ == "__main__":
    main()
