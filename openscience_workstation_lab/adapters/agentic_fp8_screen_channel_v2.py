"""Parent-admitted, one-attempt-per-lease first-24 FP8 channel screen.

This thin adapter binds the independently audited TASK4 runner to a frozen task.
Preparation and status are CPU-only; execution requires a reviewed manifest and
the exact shared resource lease. Failed attempts remain visible and are never
silently retried or overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import agentic_fp8_first_task_v4 as task4


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "openscience_workstation_lab"
COHORT = LAB / "cohorts_v1.json"
COHORT_SHA256 = "799fdb572502a548e08a87d7415342b51588f07a3fc646c26da345cf719315e9"
TASK4_SHA256 = "7eb26b3f8e6b7c0e42fd04a02346147facabf77397768e95317f4e01498f2306"
MODEL_REVISION = "2173ae2effcf4237ac75bb802ad150fba2e447f2"
HARNESS_VERSION = "04d809ceab9df28f9adaed044884180159172930"
GRADER_VERSION = "2026-09-25-dependency-era-v5"
GRADER_IMAGE = "sha256:cfe2b87f4c7ccc19af13166aaf565e42925f7f157cf03b5d0914aa66107f415a"
RECEIPT_FIELDS = ("status", "instance_id", "model", "served_model_alias", "harness",
                  "model_revision", "harness_version", "grader_version", "grader_image_id",
                  "max_steps", "max_output_tokens_per_call", "sampling", "tool_timeout_seconds",
                  "model_calls", "elapsed_seconds", "verification", "error_type", "error")
EPISODE_SECONDS = 14400
UNIT_SECONDS = 15000
GPU_UUIDS = task4.previous.prior.base.GPU_UUIDS
DISK_FREE_FLOOR_BYTES = 100 * 1024**3
ORIGINAL_RESOURCE_MONITOR = task4.previous.prior.monitor


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_model_shards(model_root: Path) -> None:
    """Repeat TASK4's checkpoint-shard revision gate before overriding its task ID."""
    revision = (model_root / ".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0]
    if revision != MODEL_REVISION:
        raise RuntimeError("Model checkpoint revision differs")
    shard_names = set(json.loads((model_root / "model.safetensors.index.json").read_text())["weight_map"].values())
    if len(shard_names) != 12 or any(not (model_root / name).is_file() for name in shard_names):
        raise RuntimeError("Model shards missing")
    if any((model_root / ".cache/huggingface/download" / f"{name}.metadata").read_text().splitlines()[0]
           != revision for name in shard_names):
        raise RuntimeError("Model shard revision differs")


def monitor_with_disk(process, stop, faults, metrics, log_path, swap_path, started):
    """Keep TASK4's GPU/swap monitor and enforce the launch disk floor during execution."""
    inherited = threading.Thread(target=ORIGINAL_RESOURCE_MONITOR,
        args=(process, stop, faults, metrics, log_path, swap_path, started), daemon=True)
    inherited.start()
    while inherited.is_alive() and not stop.is_set():
        try:
            if shutil.disk_usage(LAB).free < DISK_FREE_FLOOR_BYTES:
                raise RuntimeError("100 GiB disk free-space floor breached")
        except (OSError, RuntimeError) as exc:
            faults.append(repr(exc))
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            stop.set()
            break
        stop.wait(2)
    inherited.join()
    if not stop.is_set() and not faults:
        faults.append("Inherited resource monitor exited without a stop request")
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        stop.set()


def cohort() -> dict:
    if sha(COHORT) != COHORT_SHA256 or sha(Path(task4.__file__)) != TASK4_SHA256:
        raise RuntimeError("Frozen cohort or qualified TASK4 adapter changed")
    data = json.loads(COHORT.read_text())
    if len(data["stage_one_24"]) != 24 or len(set(data["stage_one_24"])) != 24:
        raise RuntimeError("Frozen first24 is not 24 unique tasks")
    return data


def paths(index: int) -> tuple[str, Path, Path, Path, str]:
    tasks = cohort()["stage_one_24"]
    if not 1 <= index <= len(tasks):
        raise ValueError("index must be 1..24")
    task_id = tasks[index - 1]
    run_id = f"AGENTICFP8SCREENCHV2{index:02d}"
    return (task_id, LAB / "configs" / f"agentic_fp8_screen_channel_v2_{index:02d}.json",
            LAB / "experiments" / run_id, LAB / "experiments" / run_id / "episode", run_id)


def expected(index: int) -> dict:
    task_id, manifest_path, artifact, episode, run_id = paths(index)
    row = next(x for x in cohort()["agentic_baseline_48"] if x["instance_id"] == task_id)
    snapshot = ROOT / "data/snapshots" / f"{task_id}.tgz"
    baseline = ROOT / row["result_path"]
    if not snapshot.is_file() or sha(baseline) != row["result_sha256"]:
        raise RuntimeError(f"Frozen task or BF16 baseline missing/drifted: {task_id}")
    saved = json.loads(baseline.read_text())
    if (saved.get("status") != "complete" or saved.get("instance_id") != task_id or
            saved.get("model_revision") != MODEL_REVISION or
            saved.get("harness") != "mini-swe-agent" or
            saved.get("max_steps") is not None or
            saved.get("max_output_tokens_per_call") != 65536 or
            saved.get("sampling") is not None or
            saved.get("elapsed_seconds") != row["elapsed_seconds"]):
        raise RuntimeError(f"Frozen BF16 baseline controls differ: {task_id}")
    if json.loads((ROOT / "benchmarks/task_ids.json").read_text()).count(task_id) != 1:
        raise RuntimeError("Canonical task index missing or duplicate")
    runner = [str(task4.RUNNER_PYTHON), str(ROOT / "benchmarks/run_one.py"),
              "--model", "agentic-27b", "--harness", "mini-swe-agent",
              "--instance", task_id, "--base-url", "http://127.0.0.1:8036/v1",
              "--served-model-alias", task4.MODEL, "--context", "262144",
              "--max-output-tokens", "65536", "--output-dir", str(episode)]
    request = {"artifact_root": str(artifact), "physical_gpu_indices": [2, 3, 4],
               "gpu_uuids": GPU_UUIDS, "ports": [8036], "cpu_threads": 8,
               "host_ram_peak_gib_estimate": 64, "host_ram_reserve_gib": 32,
               "docker_slots": 1, "disk_free_min_gib": 100,
               "disk_output_quota_gib": 4, "per_gpu_peak_vram_gib_estimate": 21,
               "per_gpu_reserve_gib": 2, "timeout_seconds": UNIT_SECONDS,
               "timeout_stop_seconds": 90}
    return {"schema_version": 1, "id": run_id, "parent": "AGENTICFP8TASK4",
            "status": "candidate_pending_independent_review",
            "admission": "candidate_pending_independent_review",
            "adapter_sha256": sha(Path(__file__).resolve()),
            "task_id": task_id, "cohort_position_one_based": index,
            "cohort_sha256": COHORT_SHA256, "task_snapshot_sha256": sha(snapshot),
            "matched_baseline_sha256": row["result_sha256"],
            "baseline_elapsed_seconds": row["elapsed_seconds"],
            "episode_deadline_seconds": EPISODE_SECONDS,
            "command": [sys.executable, str(Path(__file__).resolve()), "--execute", "--index", str(index)],
            "runner_argv": runner, "server_argv": task4.SERVER_ARGS,
            "model_revision": MODEL_REVISION, "seed": None,
            "sampling_overrides": None, "max_steps": None,
            "max_output_tokens_per_call": 65536,
            "resource_request": request,
            "comparison_note": "Historical BF16 wall cap/server/GPU/sampling not matched; report paired outcomes with this limitation. disk_output_quota_gib is an admission estimate, not a runtime filesystem quota; a 100 GiB free-space floor is monitored during the task.",
            "independent_review": None}


def manifest(index: int) -> dict:
    _, path, _, _, _ = paths(index)
    actual = json.loads(path.read_text())
    standard = expected(index)
    mutable = {"status", "admission", "independent_review"}
    if {k: v for k, v in actual.items() if k not in mutable} != {
            k: v for k, v in standard.items() if k not in mutable}:
        raise RuntimeError("Screen manifest controls changed")
    if (actual["status"], actual["admission"]) not in {
            ("candidate_pending_independent_review", "candidate_pending_independent_review"),
            ("approved_for_one_bounded_task", "approved_after_independent_review")}:
        raise RuntimeError("Screen manifest admission changed")
    return actual


def verified_outcome(index: int) -> dict | None:
    task_id, manifest_path, artifact, episode, _ = paths(index)
    receipt_path = artifact / "receipt.json"
    result_path = episode / "result.json"
    if not receipt_path.exists():
        return None
    if not result_path.exists():
        raise RuntimeError(f"{task_id}: receipt without verifier result; preserve failed attempt")
    receipt, result = json.loads(receipt_path.read_text()), json.loads(result_path.read_text())
    baseline_row = next(x for x in cohort()["agentic_baseline_48"] if x["instance_id"] == task_id)
    baseline_path = ROOT / baseline_row["result_path"]
    if sha(baseline_path) != baseline_row["result_sha256"]:
        raise RuntimeError(f"{task_id}: frozen BF16 baseline drifted")
    baseline = json.loads(baseline_path.read_text())
    task_result = receipt.get("task_result") or {}
    if (receipt.get("manifest_sha256") != sha(manifest_path) or
            receipt.get("status") != "task_and_verifier_complete" or
            receipt.get("runner_exit_code") != 0 or
            receipt.get("cleanup_state") != "owned_containers_removed" or
            receipt.get("remaining_owned_container_ids") or
            result.get("status") != "complete" or result.get("instance_id") != task_id or
            result.get("model") != "agentic-27b" or
            result.get("served_model_alias") != task4.MODEL or
            result.get("model_revision") != MODEL_REVISION or
            result.get("harness") != "mini-swe-agent" or
            result.get("context_window") != 262144 or
            result.get("harness_version") != HARNESS_VERSION or
            any(result.get(field) != baseline.get(field) for field in
                ("repo", "base_commit", "snapshot_head", "runner_revision")) or
            result.get("grader_version") != GRADER_VERSION or
            result.get("grader_image_id") != GRADER_IMAGE or
            not task4.matched_budget(result) or
            any(task_result.get(field) != result.get(field) for field in RECEIPT_FIELDS) or
            type((result.get("verification") or {}).get("resolved")) is not bool):
        raise RuntimeError(f"{task_id}: incomplete or inconsistent attempt; adjudication required")
    return {"task_id": task_id, "resolved": result["verification"]["resolved"],
            "elapsed_seconds": result.get("elapsed_seconds"),
            "result_sha256": sha(result_path), "receipt_sha256": sha(receipt_path)}


def prepare() -> None:
    for index in range(1, 25):
        _, path, _, _, _ = paths(index)
        desired = expected(index)
        if path.exists():
            manifest(index)
        else:
            path.write_text(json.dumps(desired, indent=2) + "\n")
    print("Prepared or verified 24 frozen one-attempt manifests; no jobs launched")


def status() -> list[dict]:
    rows = []
    for index in range(1, 25):
        task_id, path, artifact, _, run_id = paths(index)
        if not path.exists():
            state = "not_prepared"
        else:
            manifest(index)
            try:
                outcome = verified_outcome(index)
                state = "verified_complete" if outcome else (
                    "attempt_artifacts_present" if artifact.exists() and any(artifact.iterdir())
                    else "prepared")
            except RuntimeError:
                state = "requires_adjudication"
        rows.append({"index": index, "id": run_id, "task_id": task_id, "state": state})
    return rows


def owned_lease(run_id: str, unit: str) -> None:
    state = json.loads(task4.previous.prior.base.STATE.read_text())
    matches = [x for x in state["active_lab_jobs"] if x.get("id") == run_id]
    if (len(matches) != 1 or matches[0].get("unit") != unit or
            matches[0].get("gpu_uuids") != GPU_UUIDS or
            matches[0].get("ports") != [8036] or matches[0].get("docker_slots") != 1):
        raise RuntimeError("Exact parent-owned GPU/Docker lease not active")
    main_pid = subprocess.run(["systemctl", "--user", "show", unit,
                               "-p", "MainPID", "--value"], capture_output=True,
                              text=True, check=True).stdout.strip()
    if main_pid != str(os.getpid()):
        raise RuntimeError("Execution is not the leased systemd unit main process")


def run(index: int) -> None:
    current = manifest(index)
    if current["admission"] != "approved_after_independent_review":
        raise RuntimeError("Independent review not approved")
    review = current["independent_review"] or {}
    report = Path(review.get("artifact_path", ""))
    if (review.get("decision") != "approved" or not report.is_file() or
            not report.resolve().is_relative_to(LAB / "reports") or
            sha(report) != review.get("artifact_sha256") or
            "APPROVED_AGENTICFP8SCREENCHV2" not in report.read_text()):
        raise RuntimeError("Independent review artifact absent or changed")
    task_id, path, artifact, episode, run_id = paths(index)
    if verified_outcome(index) is not None:
        raise RuntimeError("Verified attempt already complete; no duplicate run")
    if artifact.exists() and any(artifact.iterdir()):
        # lease_run creates code_snapshot/unit.log before process start. Those
        # are permitted; all other partial attempt artifacts require review.
        extras = {p.name for p in artifact.iterdir()} - {
            "code_snapshot", "unit.log", "launch.json", "parent_admission.json"}
        if extras:
            raise RuntimeError(f"Prior attempt artifacts need adjudication: {sorted(extras)}")
    if sha(ROOT / "data/snapshots" / f"{task_id}.tgz") != current["task_snapshot_sha256"]:
        raise RuntimeError("Task snapshot drift")
    if sha(ROOT / "benchmarks/run_one.py") != task4.SOURCE_PINS["benchmarks/run_one.py"]:
        raise RuntimeError("Runner source drift")
    task4.check_runner_environment()
    if task4.replay()["status"] != "auto_tool_protocol_pass":
        raise RuntimeError("Pinned automatic tool protocol failed")
    model_root = ROOT / "models/agentic-27b"
    validate_model_shards(model_root)
    for relative, digest in task4.SOURCE_PINS.items():
        if sha(ROOT / relative) != digest:
            raise RuntimeError(f"Pinned source drift: {relative}")
    unit = f"grpo-lab-{run_id.lower()}.service"
    # Bind TASK4's qualified task/ownership/cleanup implementation for this
    # process only. The existing source and its historical artifacts stay fixed.
    task4.MANIFEST, task4.ARTIFACT, task4.EPISODE = path, artifact, episode
    task4.UNIT, task4.TASK_ID = unit, task_id
    task4.EPISODE_DEADLINE_SECONDS = EPISODE_SECONDS
    task4.SOURCE_PINS = {**task4.SOURCE_PINS,
                         f"data/snapshots/{task_id}.tgz": current["task_snapshot_sha256"],
                         str((ROOT / "benchmarks/results/agentic-27b/mini-swe-agent" /
                              task_id / "result.json").relative_to(ROOT)):
                             current["matched_baseline_sha256"]}
    task4.validate = lambda unused: None
    task4.reviewed = lambda unused: None
    task4.owned_lease = lambda: owned_lease(run_id, unit)
    task4.previous.prior.monitor = monitor_with_disk
    task4.execute(current)


def main() -> None:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--status", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.status:
        print(json.dumps(status(), indent=2))
    else:
        if args.index is None:
            parser.error("--execute requires --index")
        run(args.index)


if __name__ == "__main__":
    main()
