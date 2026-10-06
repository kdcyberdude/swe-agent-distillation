"""Read-only primary Boolean reward join for a completed real task #5 group.

This does not admit a learner update. Resident policy identity, serving/learner
parity, natural-context backward, and optimizer skip remain separate gates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import binary_group_reward_v1 as binary
import group_rollout_real5_v1 as controller
import prepare_qat_rollouts as prepared


LAB = Path(__file__).resolve().parents[1]
SELECTION = LAB / "configs/next_group_selection.json"


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _load(path: Path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _jsonl(path: Path):
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.splitlines() if line.strip()], hashlib.sha256(raw).hexdigest()


def _option(command: list[str], name: str) -> str:
    _require(command.count(name) == 1, f"exactly one {name} required")
    index = command.index(name)
    _require(index + 1 < len(command), f"{name} value missing")
    return command[index + 1]


def _score_complete_group(group_path: Path, *, validate_episode, segments_from_capture) -> dict:
    """Join six actual runner results and exact captured action segments.

    Validators are explicit here to permit CPU fixtures. Public callers use
    the existing runner and compaction validators. No files are changed.
    """
    group_path = Path(group_path).resolve()
    _require(group_path.name == "group_real5_v1.json", "expected real5 group receipt")
    group_dir = group_path.parent
    group, group_hash = _load(group_path)
    selection, selection_hash = _load(SELECTION)
    primary = selection["primary"]
    _require(group.get("schema_version") == 1 and group.get("status") == "complete",
             "group is incomplete")
    _require(group.get("task_number") == primary["task_number"] == 5 and
             group.get("task", {}).get("instance_id") == primary["instance_id"] == controller.TASK,
             "predeclared task changed")
    _require(group.get("selection_sha256") == selection_hash and
             group.get("snapshot_sha256") and group.get("snapshot_head") and
             group.get("server_config_sha256"), "group source provenance missing or changed")
    _require(group.get("retry_limit") == primary["infrastructure_retry_limit_per_attempt"] == 0 and
             group.get("seeds") == list(controller.SEEDS) and
             group.get("episode_timeout_seconds") == primary["episode_timeout_seconds"] and
             group.get("group_wall_seconds_max") == primary["group_wall_seconds_max"],
             "group selection or retry contract changed")
    entries = group.get("attempts")
    _require(isinstance(entries, list) and len(entries) == binary.GROUP_SIZE,
             "exactly six saved attempts required")

    attempts = []
    segment_receipts = {}
    source_hashes = {str(group_path): group_hash, str(SELECTION): selection_hash}
    service_binding = None
    for index, entry in enumerate(entries):
        seed = controller.SEEDS[index]
        _require(isinstance(entry, dict) and entry.get("attempt_index") == index and
                 entry.get("seed") == seed and entry.get("status") == "complete",
                 f"attempt {index} missing, reordered, or incomplete")
        run_dir = (group_dir / f"attempt_{index:02d}_seed_{seed}").resolve()
        _require(run_dir.is_dir() and Path(entry.get("run_dir", "")).resolve() == run_dir,
                 f"attempt {index} run directory differs")
        cleanup = entry.get("docker_cleanup")
        _require(isinstance(cleanup, dict) and cleanup.get("reconciled") is True and
                 cleanup.get("owned_after") == [] and
                 entry.get("service_before") == entry.get("service_after") and
                 isinstance(entry.get("service_before"), dict),
                 f"attempt {index} cleanup or service witness differs")
        if service_binding is None:
            service_binding = entry["service_before"]
        _require(entry["service_before"] == service_binding,
                 "service witness changed between attempts")
        command = entry.get("command")
        _require(isinstance(command, list) and all(isinstance(x, str) for x in command),
                 f"attempt {index} command missing")
        server_config = Path(_option(command, "--server-config")).resolve()
        _require(server_config.is_file() and controller.prior.sha256(server_config) ==
                 group["server_config_sha256"], "server configuration changed")
        base_url = _option(command, "--base-url")
        controller.prior.validate_url(base_url)
        binding = entry["service_before"]
        _require(binding.get("config_sha256") == group["server_config_sha256"] and
                 binding.get("port") == urlsplit(base_url).port and
                 binding.get("adapter_request") is None and
                 all(isinstance(binding.get(key), str) and binding[key] for key in
                     ("unit", "invocation_id", "cgroup", "worker_uuid")) and
                 all(type(binding.get(key)) is int and binding[key] > 0 for key in
                     ("main_pid", "main_start_ticks", "worker_pid", "worker_start_ticks",
                      "endpoint_owner_pid")),
                 f"attempt {index} service receipt incomplete")
        source_hashes[str(server_config)] = group["server_config_sha256"]
        args = argparse.Namespace(task=controller.TASK, group_dir=group_dir,
                                  seed_base=controller.SEEDS[0], base_url=base_url,
                                  server_config=server_config,
                                  context=primary["combined_tokens_per_call"],
                                  input_cap=primary["input_tokens_per_call"],
                                  output_cap=primary["output_tokens_per_call"],
                                  max_steps=primary["max_steps_per_attempt"],
                                  tool_timeout_seconds=primary["tool_timeout_seconds"])
        _require(command == controller.prior.command(args, index),
                 f"attempt {index} runner command differs")
        receipt = validate_episode(run_dir, task=group["task"], seed=seed, args=args,
                                   snapshot_sha=group["snapshot_sha256"],
                                   expected_head=group["snapshot_head"],
                                   server_sha=group["server_config_sha256"])
        _require(receipt.get("status") == "complete" and all(
            entry.get(key) == receipt.get(key) for key in
            ("status", "rollout_id", "model_revision", "snapshot_head", "grader_version",
             "grader_image_id", "resolved", "calls", "started_at", "finished_at")),
            f"attempt {index} runner receipt differs")

        result_path = run_dir / "result.json"
        calls_path = run_dir / "training_calls.jsonl"
        requests_path = run_dir / "context_requests.jsonl"
        events_path = run_dir / "context_events.jsonl"
        trajectory_path = run_dir / "trajectory.json"
        result, source_hashes[str(result_path)] = _load(result_path)
        calls, source_hashes[str(calls_path)] = _jsonl(calls_path)
        requests, source_hashes[str(requests_path)] = _jsonl(requests_path)
        trajectory, source_hashes[str(trajectory_path)] = _load(trajectory_path)
        events = []
        if events_path.exists():
            events, source_hashes[str(events_path)] = _jsonl(events_path)
        _require(result.get("rollout_id") == receipt["rollout_id"] and
                 result.get("model_revision") == receipt["model_revision"] and
                 result.get("verification", {}).get("resolved") == receipt["resolved"] and
                 isinstance(trajectory.get("messages"), list),
                 f"attempt {index} result or trajectory differs")
        segments = segments_from_capture(
            requests, calls, events, result["policy_checkpoint"],
            task_id=controller.TASK, rollout_id=result["rollout_id"],
            summary_checkpoint=result["policy_checkpoint"],
            input_cap=args.input_cap, output_cap=args.output_cap, context=args.context,
            trajectory_messages=trajectory["messages"])
        _require(len(segments) == len(calls) and len(calls) == receipt["calls"],
                 f"attempt {index} action segment count differs")
        counted = []
        exact_segments = []
        for segment in segments:
            ids, mask, old = (segment.get(key) for key in
                              ("input_ids", "action_mask", "old_logprobs"))
            _require(isinstance(ids, list) and isinstance(mask, list) and
                     isinstance(old, list) and len(ids) >= 2 and
                     len(ids) == len(mask) == len(old) and
                     all(type(token) is int and token >= 0 for token in ids) and
                     all(type(active) is bool for active in mask) and
                     mask[0] is False and any(mask) and
                     all((type(value) in (int, float) and math.isfinite(value)) if active
                         else value is None for value, active in zip(old, mask)) and
                     type(segment.get("resum_segment_index")) is int and
                     segment["resum_segment_index"] >= 0,
                     "captured training segment mask/logprob differs")
            counted.append({"action_count": sum(mask)})
            exact_segments.append({"ordinal": len(exact_segments),
                                   "resum_segment_index": segment["resum_segment_index"],
                                   "action_count": sum(mask),
                                   "segment_sha256": hashlib.sha256(json.dumps(
                                       segment, sort_keys=True, separators=(",", ":")
                                   ).encode()).hexdigest()})
        segment_receipts[result["rollout_id"]] = exact_segments
        attempts.append({"result": result, "segments": counted})

    _require(controller.prior.sha256(group_path) == group_hash and
             all(controller.prior.sha256(Path(path)) == digest for path, digest in source_hashes.items()),
             "group or capture files changed during read")
    scored = binary.score_group(attempts)
    scored.update(schema_version=1, kind="real5_binary_reward_read_only_join",
                  group_receipt_sha256=group_hash, source_hashes=source_hashes,
                  segment_receipts=segment_receipts,
                  learner_update_admitted=False,
                  next_action=("skip_optimizer_scheduler_policy_version" if scored["zero_variance"]
                               else "require_separate_learner_admission"))
    return scored


def score_complete_group(group_path: Path) -> dict:
    """Public read-only scoring path with the installed runner validators."""
    return _score_complete_group(group_path,
                                 validate_episode=controller.prior.validate_episode,
                                 segments_from_capture=prepared.segments_from_capture)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(score_complete_group(args.group), indent=2))


if __name__ == "__main__":
    main()
