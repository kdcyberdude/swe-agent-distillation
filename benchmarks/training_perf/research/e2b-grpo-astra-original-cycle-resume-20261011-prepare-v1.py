# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Bounded current pins/fixture successor; does not issue runtime authority."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P = "e2b-grpo-astra-original-cycle-resume-20261011-"
OLD = "e2b-grpo-original-cycle-current-admission-prep-resume-20261011-"


def check_fixture(packet, task, ids, partition):
    if packet["task_id"] != "fastapi_14301" or ids[4] != packet["task_id"] or task["instance_id"] != packet["task_id"]:
        raise ValueError("Canonical original task5 required")
    if packet["seeds"] != list(range(731731, 731737)) or packet["rollout_budget"]["max_steps"] != 8 or packet["learner_sequence_max"] != 8192:
        raise ValueError("Original K6/seeds/budget required")
    groups = {role: {task["instance_id"] for cluster in clusters for task in cluster["tasks"]}
              for role, clusters in partition["partitions"].items()}
    if task["instance_id"] not in groups["train"] or any(task["instance_id"] in groups[role] for role in ("test", "validation", "quarantine")):
        raise ValueError("Original task must remain exclusively TRAIN")
    if task["base_commit"] != "972a967d5d3fa24d450637c36c6b7ad1f1d8c1b6" or not task["patch"] or not task["test_patch"]:
        raise ValueError("Original upstream fixture/reference/test patch required")
    return dict(task_id=task["instance_id"], canonical_index=5, base_commit=task["base_commit"],
                repo=task["repo"], created_at=task["created_at"],
                reference_patch_sha256=hashlib.sha256(task["patch"].encode()).hexdigest(),
                test_patch_sha256=hashlib.sha256(task["test_patch"].encode()).hexdigest(), TRAIN_only=True)


def build():
    started = time.monotonic()
    spec = importlib.util.spec_from_file_location("_named_reader", HERE / (P + "inspect-v1.py"))
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    read = reader.read
    packet_path = HERE / "e2b-grpo-eight-request-resume-20261008-packet-v1.json"
    packet = json.loads(read(packet_path))
    prep = json.loads(read(HERE / (OLD + "preparation-v1.json")))
    source_pins = {}
    for path, expected in prep["source_sha256"].items():
        path = Path(path)
        if path.suffix == ".py" and path.is_relative_to(ROOT / "benchmarks") and not path.is_relative_to(ROOT / "benchmarks/results"):
            raw = read(path)
            actual = hashlib.sha256(raw).hexdigest()
            if actual != expected:
                raise ValueError("Source changed: " + str(path))
            ast.parse(raw, filename=str(path))
            source_pins[str(path)] = actual
    task_path = ROOT / "data/tasks.jsonl"
    raw = read(task_path)
    task_sha = hashlib.sha256(raw).hexdigest()
    if task_sha != packet["source_sha256"][str(task_path)]:
        raise ValueError("Task registry content changed")
    matches = [row for line in raw.splitlines() if (row := json.loads(line))["instance_id"] == packet["task_id"]]
    if len(matches) != 1:
        raise ValueError("Exactly one original task row required")
    ids_path = ROOT / "benchmarks/task_ids.json"
    partition_path = ROOT / "grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json"
    values = []
    for path in (ids_path, partition_path):
        raw = read(path)
        if hashlib.sha256(raw).hexdigest() != packet["source_sha256"][str(path)]:
            raise ValueError("Original task index/partition changed")
        values.append(json.loads(raw))
    fixture = check_fixture(packet, matches[0], *values)
    fixture["tasks_sha256"] = task_sha
    snapshot_path = ROOT / "data/snapshots/fastapi_14301.tgz"
    stat = snapshot_path.stat()
    calibration = json.loads(read(ROOT / "benchmarks/results/calibration/fastapi_14301/result.json"))
    reset = json.loads(read(HERE / "e2b-published-snapshot-reset-v2-CPU-preparation.json"))
    if reset["snapshot"]["sha256"] != packet["identity"]["snapshot_sha256"]:
        raise ValueError("Original reset lineage mismatch")
    ref_paths = [ROOT / "benchmarks/run_one.py", ROOT / "benchmarks/pin_fastapi.py", ROOT / "data/sandbox/setup.py",
                 HERE / "e2b_public_episode_v1.py", HERE / "e2b_public_episode_v2.py",
                 HERE / "e2b_full_cycle_parent_v3.py", HERE / "e2b-fastapi14301-upstream-commit-v1.json",
                 HERE / (P + "refcheck-v1.py")]
    ref_pins = {}
    for path in ref_paths:
        raw = read(path)
        current = hashlib.sha256(raw).hexdigest()
        if str(path) in packet["source_sha256"] and current != packet["source_sha256"][str(path)]:
            raise ValueError("Refcheck dependency changed")
        ref_pins[str(path)] = current
    deferred = []
    for path, expected in packet["source_sha256"].items():
        if path not in source_pins:
            value = Path(path).stat()
            deferred.append(dict(path=path, bytes=value.st_size, expected_sha256=expected, content_verified=False))
    return dict(schema="e2b_original_cycle_current_sources_fixture_readiness_v1", source_fixture_passed=True,
        cycle_preparation_unchanged=str(HERE / (OLD + "preparation-v1.json")), current_source_sha256=source_pins,
        refcheck_source_sha256=ref_pins, fixture=fixture,
        snapshot=dict(path=str(snapshot_path), bytes=stat.st_size, expected_sha256=packet["identity"]["snapshot_sha256"],
                      content_verified=False, imported_HEAD=reset["snapshot"]["published_fast_import_HEAD"],
                      upstream_and_imported_tree=reset["snapshot"]["tree"]),
        historical_calibration=dict(reference_passed=calibration["reference_patch"]["resolved"],
            grader_version=calibration["grader_version"], grader_image_id=calibration["grader_image_id"],
            current_image_verified=False, source_task_snapshot_bound=False, baseline_present="unmodified_baseline" in calibration),
        deferred_original_registry=deferred, deferred_bytes=sum(row["bytes"] for row in deferred),
        cost=dict(CPU=44, math_threads=1, RAM_limit_bytes=2**30, wall_limit_seconds=180,
                  read_limit_bytes=reader.LIMIT, actual_bytes_read=reader.used, reads=reader.reads,
                  seconds=time.monotonic()-started, peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        pending_root_actions=["Independent nested original-cycle helper review and refcheck worker review",
            "Root pins current Docker image; run bounded original reference/baseline refcheck or reuse an exact current bound receipt",
            "Admit actual large saved-reference reconstruction/hashes; current source check does not waive them",
            "Seal existing original-cycle authority with current content/interpreter/owners/leases and exact full source registry",
            "Run one original serial K6 cycle; real zero variance remains no-update"],
        dispatch_allowed=False, GPU_Docker_service_queue_lease_actions=0, whole_cycle_qualified=False,
        genuine_learner_update_earned=False, quality_qualified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    if not args.prepare:
        print("Default off: no reads/actions")
    else:
        report = build()
        target = HERE / (P + "readiness-v2.json")
        with target.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(json.dumps(dict(output=str(target), source_count=len(report["current_source_sha256"]),
                              cost={k:v for k,v in report["cost"].items() if k != "reads"}, fixture=report["fixture"],
                              historical_calibration=report["historical_calibration"], deferred_bytes=report["deferred_bytes"])))
