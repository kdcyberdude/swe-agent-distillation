"""Prepare six immutable QAT captures for the BF16 serial learner; no rollout run.

This producer establishes capture/schema provenance. Actual raw-policy numerical
parity, reviewed GPU backward and the independent execution approval remain gates.
"""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import prepare_qat_rollouts as capture
import qat_recomputed_serial_execution_v2 as control
import qat_recomputed_serial_update_v1 as learner

ROOT, LAB, BASE = control.ROOT, control.LAB, control.BASE


def option(argv, name):
    control.require(argv.count(name) == 1 and argv.index(name) + 1 < len(argv),
                    f"Serving configuration must specify one {name}")
    return argv[argv.index(name) + 1]


def collect(path):
    path = Path(path).resolve()
    manifest = control.load(path)
    control.require(manifest.get("schema_version") == 1
        and manifest.get("kind") == "qat_recomputed_serial_collection_v1"
        and manifest.get("status") == "complete" and manifest.get("group_size") == 6
        and manifest.get("retry_limit") == 0 and manifest.get("base_sha256") == control.BASE_SHA
        and manifest.get("maximum_segment_tokens") in (32768, 65536),
        "A complete source-bound six-episode collection is required")
    episodes = manifest.get("episodes")
    control.require(isinstance(episodes, list) and len(episodes) == 6
        and len({e["run_dir"] for e in episodes}) == 6
        and len({e["seed"] for e in episodes}) == 6,
        "Six distinct original run directories and seeds are required")
    task_id = manifest["task_id"]
    alias = manifest["served_model_alias"]
    control.require(isinstance(alias, str) and bool(alias)
        and ((manifest["policy_version"] == "base" and alias == BASE.name
              and manifest["policy_checkpoint"] == control.BASE_SHA)
             or (manifest["policy_version"] != "base" and alias != BASE.name))
        and manifest["summary_checkpoint"] == control.BASE_SHA,
        "Actor alias/checkpoint or frozen base summary identity differs")
    number = control.load(ROOT / "benchmarks/task_ids.json").index(task_id) + 1
    control.require(manifest.get("task_number") == number
        and manifest.get("split_sha256") == control.sha(LAB / "configs/evaluation_contract.json"),
        "Canonical task number or training split changed")
    archive = ROOT / "data/snapshots" / f"{task_id}.tgz"
    archive_sha, head = control.sha(archive), capture.snapshot_head(archive)
    control.require(manifest.get("snapshot_sha256") == archive_sha
        and manifest.get("snapshot_head") == head, "Collection snapshot provenance differs")
    files = {path, archive, ROOT / "benchmarks/task_ids.json", ROOT / "data/tasks.jsonl",
             LAB / "configs/evaluation_contract.json", BASE / "config.json", Path(__file__).resolve()}
    records, details = [], {}
    for index, episode in enumerate(episodes):
        directory = Path(episode["run_dir"]).resolve()
        control.require(directory.is_relative_to(LAB / "experiments")
            and episode.get("attempt_index") == index and episode.get("exit_code") == 0,
            "Original complete attempt index/path/exit code differs")
        result_path = directory / "result.json"
        control.require(control.sha(result_path) == episode.get("result_sha256"),
                        "Original immutable result changed")
        result = control.load(result_path)
        policy = {"policy_version": manifest["policy_version"], "policy_base": BASE.name,
                  "policy_checkpoint": manifest["policy_checkpoint"]}
        control.require(all(result.get(k) == v for k, v in policy.items())
            and result.get("model") == BASE.name and result.get("served_model_alias") == alias
            and result.get("summary_model_alias") == BASE.name
            and result.get("harness") == "mini-swe-agent" and result.get("history_mode") == "summary"
            and result.get("prior_attempt_path") is None
            and result.get("sampling") == {"temperature": 1.0, "top_p": 1.0, "seed": episode["seed"]}
            and result.get("snapshot_head") == head
            and result.get("context_window") == manifest["maximum_segment_tokens"]
            and type(result.get("max_output_tokens_per_call")) is int
            and 1 <= result["max_output_tokens_per_call"] <= 32768,
            "Captured policy, neutral sampler, fresh attempt or serving budget differs")
        server_path = directory / "server_config.json"
        server = control.load(server_path)
        argv = server.get("argv", [])
        control.require(isinstance(argv, list) and all(isinstance(x, str) for x in argv)
            and Path(server.get("model_path", "")).resolve() == BASE.resolve()
            and option(argv, "--served-model-name") == BASE.name
            and option(argv, "--logprobs-mode") == "raw_logprobs"
            and option(argv, "--max-lora-rank") == "32"
            and "--no-async-scheduling" in argv,
            "Captured serving must use the exact QAT model and explicit raw logprobs")
        calls = capture.jsonl(directory / "training_calls.jsonl")
        requests = capture.jsonl(directory / "context_requests.jsonl")
        events_path = directory / "context_events.jsonl"
        events = capture.jsonl(events_path) if events_path.exists() else []
        trajectory = control.load(directory / "trajectory.json")
        detail = {}
        segments = capture.segments_from_capture(requests, calls, events,
            manifest["policy_checkpoint"], summary_checkpoint=manifest["summary_checkpoint"],
            input_cap=32768, output_cap=32768, context=manifest["maximum_segment_tokens"],
            trajectory_messages=trajectory["messages"], detail_out=detail)
        verdict = result.get("verification", {})
        control.require(type(verdict.get("resolved")) is bool,
                        "Binary verifier outcome is required")
        record = {"task_id": task_id, "rollout_id": result["rollout_id"], **policy,
            "policy_precision": "quantized", "base_checkpoint_sha256": control.BASE_SHA,
            "reward": float(verdict["resolved"]),
            "reward_source": "grader:" + result["grader_version"] + ":" + result["grader_image_id"],
            "segments": segments, "request_token_counts": [
                {"input_tokens": len(c["prompt_token_ids"]), "output_tokens": len(c["completion_token_ids"])}
                for c in calls]}
        records.append(record)
        details[record["rollout_id"]] = detail
        files.update(directory / name for name in ("result.json", "training_calls.jsonl",
            "context_requests.jsonl", "trajectory.json", "verification_pytest.log",
            "verification_setup.log", "agent.patch", "server_config.json"))
        if events_path.exists():
            files.add(events_path)
    # Full file hashing is CPU streaming, not model loading. Run it only after
    # the real capture schema/raw-mode checks above pass.
    control.require(control.sha(BASE / "model.safetensors") == control.BASE_SHA,
                    "Actual QAT checkpoint bytes differ")
    files.add(BASE / "model.safetensors")
    proof = {"schema_version": 1, "kind": "qat_recomputed_serial_preparation_v1",
        "source_model_sha256": control.BASE_SHA, "task_id": task_id, "task_number": number,
        "snapshot_sha256": archive_sha, "snapshot_head": head,
        "collection_manifest": {"path": str(path), "sha256": control.sha(path)},
        "summary_checkpoint": manifest["summary_checkpoint"],
        "verified_episode_sources": [{"run_dir": str(Path(e["run_dir"]).resolve())} for e in episodes],
        "source_hashes": {str(p.resolve()): control.sha(p) for p in sorted(files)},
        "compaction_details_by_rollout": details,
        "learner_compatible": True,
        "qualification_scope": "Raw capture/schema compatibility only; GPU execution, loaded serving values and raw-policy numerical parity remain independently gated."}
    control.verify_episode_sources(proof, records,
        SimpleNamespace(maximum_segment_tokens=manifest["maximum_segment_tokens"]))
    payload = (json.dumps(records, indent=2, allow_nan=False) + "\n").encode()
    proof["output_sha256"] = hashlib.sha256(payload).hexdigest()
    mean = sum(r["reward"] for r in records) / 6
    proof["reward_variance"] = sum((r["reward"] - mean) ** 2 for r in records) / 6
    proof["informative_update"] = proof["reward_variance"] > 0
    # Use the frozen learner's actual complete schema/partition/token validator.
    with tempfile.TemporaryDirectory() as temporary:
        trial = Path(temporary) / "prepared_rollouts.json"
        trial.write_bytes(payload)
        learner.validate_rollouts(trial, manifest["policy_version"], control.BASE_SHA,
                                  manifest["maximum_segment_tokens"])
    return records, proof


def write(output, records, proof):
    """Publish the preparation as a new directory; never replace an old group."""
    import os
    import shutil

    output = Path(output).resolve()
    control.require(output.is_relative_to(LAB / "experiments"), "Output must be a new lab experiment")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="." + output.name + ".", dir=output.parent))
    try:
        payload = (json.dumps(records, indent=2, allow_nan=False) + "\n").encode()
        control.require(hashlib.sha256(payload).hexdigest() == proof["output_sha256"], "Prepared payload changed")
        for name, data in (("prepared_rollouts.json", payload), ("prepared_rollouts_provenance.json",
                (json.dumps(proof, indent=2, allow_nan=False) + "\n").encode())):
            with (temporary / name).open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        # mkdir is the exclusive ownership claim. A failed copy retains its
        # directory for adjudication and cannot be silently retried/overwritten.
        output.mkdir()
        for path in temporary.iterdir():
            os.link(path, output / path.name)
    finally:
        shutil.rmtree(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("--output is required to publish a new preparation")
    records, proof = collect(args.collection)
    if not args.check_only:
        write(args.output, records, proof)
    print(json.dumps({"rollouts": len(records), "rewards": [r["reward"] for r in records],
        "informative_update": proof["informative_update"], "GPU_launched": False,
        "written": not args.check_only}))


if __name__ == "__main__":
    main()
