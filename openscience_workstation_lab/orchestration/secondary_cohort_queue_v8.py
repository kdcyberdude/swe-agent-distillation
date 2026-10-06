"""Run the frozen remaining FP8 competition32k tasks without manual handoff."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV8_CPU1"
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
import lease_run_parallel_v1 as lease
import qatservicev90_eval_parent_support_v1 as parent
from queue_actor_ids_v2 import actor_ids


def write(path, value):
    parent.create(path, value)


def source_gate():
    package = json.loads((OUT / "candidate_package.json").read_text())
    for relative, expected in package["source_sha256"].items():
        if parent.sha(ROOT / relative) != expected:
            raise RuntimeError(f"Secondary queue source changed: {relative}")
    authorization = json.loads((OUT / "parent_authorization_v1.json").read_text())
    report = ROOT / authorization["review_path"]
    decision = json.loads(report.read_text())
    if (parent.sha(report) != authorization["review_sha256"]
            or parent.sha(OUT / "candidate_package.json") != authorization["candidate_package_sha256"]
            or decision.get("approval_marker") != "APPROVED_SECONDARY_COHORT_QUEUE_V8"
            or decision.get("candidate_package_sha256") != authorization["candidate_package_sha256"]):
        raise RuntimeError("Exact independent secondary queue review changed")
    return authorization


def terminal(manifest, owner):
    parent.terminal_owned(parent.Ops(), owner)
    artifact = Path(manifest["resource_request"]["artifact_root"])
    receipt = json.loads((artifact / "receipt.json").read_text())
    ids, actor_observation = actor_ids(manifest, receipt)
    if (not isinstance(ids, list) or not ids or receipt.get("remaining_owned_container_ids") != []
            or receipt.get("cleanup_state") != "owned_containers_removed" or receipt.get("monitor_faults")):
        raise RuntimeError("Secondary original actor cleanup or resource monitor unresolved")
    for cid in ids:
        if not isinstance(cid, str) or len(cid) != 64 or any(c not in "0123456789abcdef" for c in cid):
            raise RuntimeError("Secondary original actor full ID absent")
        result = subprocess.run(["docker", "inspect", cid], capture_output=True, text=True, timeout=8)
        if result.returncode == 0 or "no such object" not in result.stderr.lower():
            raise RuntimeError("Secondary original actor is not confirmed absent")
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True, timeout=8).stdout
    if any(uuid in apps for uuid in manifest["resource_request"]["gpu_uuids"]):
        raise RuntimeError("Secondary GPUs remain occupied")
    with lease.LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(lease.STATE.read_text())
        saved = [row for row in state["leases"] if row.get("id") == manifest["id"]]
        if len(saved) != 1 or saved[0]["main_pid_at_launch"] != str(owner["main_pid"]):
            raise RuntimeError("Secondary original lease PID changed")
        saved[0]["ended_utc"] = datetime.now(timezone.utc).isoformat()
        state["active_lab_jobs"] = [row for row in state["active_lab_jobs"] if row["id"] != manifest["id"]]
        lease.atomic_json(lease.STATE, state)
    return {"receipt_sha256": parent.sha(artifact / "receipt.json"), "status": receipt["status"],
            "task_result": receipt.get("task_result"), "original_actor_fullIDs_absent": ids, "actor_observation": actor_observation}


def wait_terminal(manifest, owner):
    while parent.Ops().show(owner["unit"])["ActiveState"] in {"active", "activating", "deactivating"}:
        time.sleep(1)
    return terminal(manifest, owner)


def main():
    authorization = source_gate()
    predecessor = authorization["predecessor"]
    predecessor_path = ROOT / predecessor["manifest_path"]
    if parent.sha(predecessor_path) != predecessor["manifest_sha256"]:
        raise RuntimeError("Original predecessor manifest changed")
    result = wait_terminal(json.loads(predecessor_path.read_text()), predecessor["owner"])
    write(OUT / "predecessor_terminal_v1.json", result)
    for row in json.loads((OUT / "prospective_queue_v1.json").read_text())["remaining_tasks"]:
        source_gate()
        if json.loads((ROOT / "workstation_campaign/parallel_plan_v1.json").read_text())["six_gpu_drain"]["current_ready"]:
            write(OUT / "yielded_to_six_GPU_v1.json", {"next_task": row["canonical_task_number"]})
            return
        manifest_path = ROOT / row["manifest_path"]
        manifest = json.loads(manifest_path.read_text())
        candidate = ROOT / row["candidate_manifest_path"]
        report = ROOT / row["individual_review_path"]
        decision = json.loads(report.read_text())
        frozen = json.loads(candidate.read_text())
        mutable = {"status", "admission", "independent_review"}
        if ({k: v for k, v in manifest.items() if k not in mutable}
                != {k: v for k, v in frozen.items() if k not in mutable}
                or manifest.get("status") != "approved_for_one_bounded_task"
                or manifest.get("admission") != "approved_after_independent_review"):
            raise RuntimeError("Secondary immutable manifest controls changed")
        if (parent.sha(candidate) != row["candidate_manifest_sha256"]
                or decision.get("approval_marker") != "APPROVED_AGENTICFP8COMP32KV1"
                or decision.get("candidate_manifest_sha256") != row["candidate_manifest_sha256"]
                or decision.get("source_sha256") != manifest["source_sha256"]
                or decision.get("decision") != "approved"
                or parent.sha(report) != authorization["individual_reviews"][str(row["canonical_task_number"])]["artifact_sha256"]
                or manifest.get("independent_review") != authorization["individual_reviews"][str(row["canonical_task_number"])]):
            raise RuntimeError("Frozen individual task approval differs")
        running = subprocess.run(["docker", "ps", "-q", "--no-trunc"], capture_output=True, text=True,
                                 check=True, timeout=8).stdout.splitlines()
        state = json.loads(lease.STATE.read_text())
        reserved = sum(job.get("docker_slots", 0) for job in state["leases"]
                       if lease.unit_state(job["unit"])[0] in {"active", "activating", "deactivating"})
        if len(running) > min(1, reserved):
            raise RuntimeError("Existing Docker work exceeds the other leased task slot")
        # Keep attempt receipts outside the task artifact: the unchanged driver
        # permits only the lease snapshot/log and parent_admission there.
        attempt = OUT / f"task_{row['canonical_task_number']:02d}"
        attempt.mkdir(mode=0o700)
        write(attempt / "attempt.json", {"utc": datetime.now(timezone.utc).isoformat(), "row": row,
                                         "admitted_manifest_sha256": parent.sha(manifest_path)})
        command = ["/usr/bin/python3", str(ROOT / "grpo_workstation_lab/orchestration/lease_run_parallel_v1.py"), str(manifest_path)]
        launched = subprocess.run(command, capture_output=True, text=True, timeout=45)
        write(attempt / "launch_return.json", {"command": command, "returncode": launched.returncode,
                                              "stdout": launched.stdout, "stderr": launched.stderr})
        if launched.returncode:
            raise RuntimeError("Secondary launch failed; no retry")
        artifact = Path(manifest["resource_request"]["artifact_root"])
        inner = json.loads((artifact / "launch.json").read_text())
        returned = json.loads(launched.stdout)
        if (inner.get("returncode") != 0 or inner.get("argv") != lease.systemd_command(manifest)
                or inner.get("source_sha256", {}).get(str(manifest_path.relative_to(ROOT))) != parent.sha(manifest_path)
                or returned.get("id") != manifest["id"]):
            raise RuntimeError("Secondary original launch return differs")
        unit = f"grpo-lab-{manifest['id'].lower()}.service"
        invocation = parent._returned_invocation(unit, inner["stderr"])
        owner = parent.identity(parent.Ops(), unit, [manifest["command"]], invocation=invocation)
        if str(owner["main_pid"]) != returned.get("main_pid_at_launch"):
            raise RuntimeError("Secondary original launch PID differs")
        write(attempt / "original_owned.json", owner)
        write(attempt / "terminal.json", wait_terminal(manifest, owner))
    write(OUT / "queue_exhausted_v1.json", {"status": "remaining_tasks_attempted_once"})


if __name__ == "__main__":
    main()
