"""Fail-closed, CPU-only #5 binary reward to QAT learner schema dry run.

The output has the learner's rollout field names, but its provenance always
denies optimizer admission. No policy, optimizer, scheduler, or GPU is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import prepare_qat_rollouts as capture
import qat_full_update as learner
import real5_binary_reward_bridge_v1 as bridge


LAB = Path(__file__).resolve().parents[1]
MODEL = "gemma-4-31b-it-qat-w4a16-ct"
MODEL_DIGEST = LAB / "inventory/model_safetensors.sha256"
OUTPUT_NAME = "prepared_rollouts.json"
PROOF_NAME = "prepared_rollouts_provenance.json"


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bytes(records: list[dict]) -> bytes:
    return (json.dumps(records, indent=2, allow_nan=False) + "\n").encode()


def build_dry_run(group_path: Path, *, source_sha256: str) -> tuple[list[dict], dict]:
    """Validate a real group, copy exact pre-action segments, and deny update.

    A full local-model hash and resident-policy parity remain separate live
    gates; ``source_sha256`` is checked against the saved inventory digest.
    """
    group_path = Path(group_path).resolve()
    _require(group_path.name == "group_real5_v1.json", "expected real #5 group receipt")
    saved_digest = MODEL_DIGEST.read_text().split()[0]
    _require(source_sha256 == saved_digest and len(source_sha256) == 64,
             "declared QAT source digest differs from saved inventory")
    scored = bridge.score_complete_group(group_path)
    _require(scored.get("kind") == "real5_binary_reward_read_only_join" and
             scored.get("group_size") == 6 and scored.get("learner_update_admitted") is False and
             scored.get("task_id") == "fastapi_14301" and
             scored.get("policy_version") == "base" and
             scored.get("reward_source", "").endswith(":binary_resolved_v1"),
             "binary bridge output or policy differs")
    sources = scored.get("source_hashes")
    _require(isinstance(sources, dict) and sources.get(str(group_path)) ==
             scored.get("group_receipt_sha256"), "source hash inventory missing")
    _require(all(_sha(Path(path)) == digest for path, digest in sources.items()),
             "binary bridge source changed")
    group, _ = bridge._load(group_path)
    selection, _ = bridge._load(bridge.SELECTION)
    primary = selection["primary"]
    _require(group.get("status") == "complete" and len(group.get("attempts", [])) == 6 and
             len(scored.get("attempts", [])) == 6, "incomplete six-attempt group")
    records = []
    for index, (attempt, score) in enumerate(zip(group["attempts"], scored["attempts"])):
        run = group_path.parent / f"attempt_{index:02d}_seed_{attempt['seed']}"
        _require(Path(attempt["run_dir"]).resolve() == run.resolve(),
                 "attempt directory changed")
        result, _ = bridge._load(run / "result.json")
        calls, _ = bridge._jsonl(run / "training_calls.jsonl")
        requests, _ = bridge._jsonl(run / "context_requests.jsonl")
        event_file = run / "context_events.jsonl"
        events = bridge._jsonl(event_file)[0] if event_file.exists() else []
        trajectory, _ = bridge._load(run / "trajectory.json")
        _require(result.get("rollout_id") == score.get("rollout_id") and
                 float(result["verification"]["resolved"]) == score.get("reward") and
                 result.get("policy_checkpoint") == scored["policy_checkpoint"],
                 "result and binary reward differ")
        segments = capture.segments_from_capture(
            requests, calls, events, result["policy_checkpoint"],
            task_id=scored["task_id"], rollout_id=result["rollout_id"],
            summary_checkpoint=result["policy_checkpoint"],
            input_cap=primary["input_tokens_per_call"],
            output_cap=primary["output_tokens_per_call"],
            context=primary["combined_tokens_per_call"],
            trajectory_messages=trajectory["messages"])
        receipts = scored["segment_receipts"].get(result["rollout_id"])
        weights = score.get("segments")
        _require(isinstance(receipts, list) and isinstance(weights, list) and
                 len(segments) == len(receipts) == len(weights),
                 "segment receipt count differs")
        action_count = sum(sum(s["action_mask"]) for s in segments)
        _require(action_count > 0, "empty original action")
        for ordinal, (segment, receipt, weight) in enumerate(zip(segments, receipts, weights)):
            segment_sha = hashlib.sha256(json.dumps(
                segment, sort_keys=True, separators=(",", ":")
            ).encode()).hexdigest()
            count = sum(segment["action_mask"])
            _require(receipt == {"ordinal": ordinal,
                                 "resum_segment_index": segment["resum_segment_index"],
                                 "action_count": count, "segment_sha256": segment_sha},
                     "original segment changed after binary bridge")
            _require(math.isclose(weight["advantage"], score["advantage"], abs_tol=1e-12) and
                     math.isclose(weight["weight"], count / (6 * action_count),
                                  abs_tol=1e-12), "episode advantage or action weight changed")
        record = {"task_id": scored["task_id"], "rollout_id": result["rollout_id"],
                  "policy_version": scored["policy_version"], "policy_base": MODEL,
                  "policy_precision": "quantized",
                  "policy_checkpoint": scored["policy_checkpoint"],
                  "base_checkpoint_sha256": source_sha256,
                  "reward": score["reward"], "reward_source": scored["reward_source"],
                  "segments": segments}
        learner.resum.Rollout.from_dict(record)
        records.append(record)
    advantages = learner.resum.rollout_advantages(
        [learner.resum.Rollout.from_dict(record) for record in records])
    for record, score in zip(records, scored["attempts"]):
        _require(math.isclose(advantages[(record["task_id"], record["rollout_id"])],
                              score["advantage"], abs_tol=1e-12),
                 "learner and binary bridge advantage differ")
    _require(all(_sha(Path(path)) == digest for path, digest in sources.items()),
             "source changed during learner handoff")
    segment_count = sum(len(record["segments"]) for record in records)
    longest = max(len(segment["input_ids"]) for record in records
                  for segment in record["segments"])
    short_context_shape_ok = segment_count <= 256 and longest <= 8192
    proof = {"schema_version": 1, "kind": "real5_binary_learner_handoff_dry_run_v1",
             "source_model_sha256": source_sha256,
             "binary_bridge_group_sha256": scored["group_receipt_sha256"],
             "source_hashes": sources,
             "output_sha256": hashlib.sha256(_bytes(records)).hexdigest(),
             "group_size": 6, "reward_variance": scored["reward_population_std"] ** 2,
             "zero_variance": scored["zero_variance"],
             "binary_gradient_signal_present": scored["update_allowed"],
             "segment_count": segment_count, "longest_segment_tokens": longest,
             "learner_short_context_shape_ok": short_context_shape_ok,
             "learner_compatible": False, "optimizer_admission": False,
             "optimizer_step_allowed": False, "scheduler_step_allowed": False,
             "policy_version_step_allowed": False,
             "next_action": ("retain_zero_variance_baseline_no_update" if scored["zero_variance"]
                             else "require_separate_parity_length_and_live_admission"),
             "unverified": ["resident serving/model identity", "serving/learner score parity",
                            "natural-context backward and memory", "optimizer and resume",
                            "32768-input plus 32768-output combined qualification"]}
    return records, proof


def write_dry_run(output_dir: Path, records: list[dict], proof: dict) -> None:
    """Create a fresh, non-admissible learner-shaped artifact; never overwrite."""
    _require(proof.get("learner_compatible") is False and
             proof.get("optimizer_admission") is False and
             proof.get("optimizer_step_allowed") is False and
             proof.get("scheduler_step_allowed") is False and
             proof.get("policy_version_step_allowed") is False,
             "dry-run proof must prohibit all state advances")
    payload = _bytes(records)
    _require(hashlib.sha256(payload).hexdigest() == proof.get("output_sha256"),
             "dry-run records changed")
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=False)
    for name, data in ((OUTPUT_NAME, payload),
                       (PROOF_NAME, (json.dumps(proof, indent=2) + "\n").encode())):
        fd = os.open(output_dir / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    records, proof = build_dry_run(args.group, source_sha256=args.source_sha256)
    if args.output_dir is not None:
        write_dry_run(args.output_dir, records, proof)
    print(json.dumps({"rollouts": len(records), "output_sha256": proof["output_sha256"],
                      "zero_variance": proof["zero_variance"],
                      "optimizer_admission": False,
                      "learner_short_context_shape_ok": proof["learner_short_context_shape_ok"],
                      "written": args.output_dir is not None}))


if __name__ == "__main__":
    main()
