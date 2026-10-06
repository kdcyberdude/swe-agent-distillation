"""Admit the frozen native cohort one task at a time on the existing QAT service."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "openscience_workstation_lab/experiments/OPENSCIENCECOHORTV19QATV90_CPU1"
sys.path.insert(0, str(ROOT / "grpo_workstation_lab/orchestration"))
sys.path.insert(0, str(ROOT / "openscience_workstation_lab/adapters"))
import lease_run_parallel_v1 as lease
import qatservicev90_eval_parent_support_v1 as parent
import openscience_live_qat_v19 as live


def write(path, value):
    parent.create(path, value)


def source_gate():
    package = json.loads((OUT / "candidate_package.json").read_text())
    for relative, expected in package["source_sha256"].items():
        if live.sha(ROOT / relative) != expected:
            raise RuntimeError(f"Queue source changed: {relative}")
    authorization = json.loads((OUT / "parent_authorization_v1.json").read_text())
    report = ROOT / authorization["review_path"]
    decision = json.loads(report.read_text())
    if (live.sha(report) != authorization["review_sha256"]
            or live.sha(OUT / "candidate_package.json") != authorization["candidate_package_sha256"]
            or decision.get("approval_marker") != "APPROVED_NATIVE_COHORT_QUEUE_V19"
            or decision.get("candidate_package_sha256") != authorization["candidate_package_sha256"]):
        raise RuntimeError("Exact independent queue review changed")
    return authorization


def before_task(row, authorization):
    if json.loads((ROOT / "workstation_campaign/parallel_plan_v1.json").read_text())["six_gpu_drain"]["current_ready"]:
        raise RuntimeError("Root reserved all six GPUs for the ready primary job")
    state = json.loads(lease.STATE.read_text())
    reserved_docker = sum(job.get("docker_slots", 0) for job in state["leases"]
                          if lease.unit_state(job["unit"])[0] in {"active", "activating", "deactivating"})
    running = subprocess.run(["docker", "ps", "-q", "--no-trunc"], capture_output=True,
                             text=True, check=True, timeout=8).stdout.splitlines()
    if len(running) > min(1, reserved_docker):
        raise RuntimeError("Existing Docker work exceeds the other leased task slot")
    manifest_path = ROOT / row["manifest_path"]
    if live.sha(manifest_path) != row["manifest_sha256"] or live.sha(ROOT / row["public_snapshot_path"]) != row["public_snapshot_sha256"]:
        raise RuntimeError("Frozen task manifest or public snapshot changed")
    service = ROOT / "grpo_workstation_lab/experiments/QATSERVICEV90"
    manifest = json.loads(manifest_path.read_text())
    plan = {"service_root": str(service), "output_dir": manifest["command"][manifest["command"].index("--output-dir") + 1],
            "task_manifest_path": str(manifest_path), "task_manifest_sha256": live.sha(manifest_path),
            "server_config_sha256": live.sha(service / "server_config.json"),
            "service_manifest_sha256": live.sha(service / "manifest.json"),
            "service_attestation_sha256": live.sha(service / "pre_request_attestation.json"),
            "service_promotion_sha256": live.sha(service / "promotion.json")}
    proof = live.attest(plan, require_own_lease=False, require_full_lifetime=True)
    if (proof["invocation_id"] != authorization["service_invocation_id"]
            or proof["main_pid"] != authorization["service_main_pid"]):
        raise RuntimeError("Original QAT service changed")
    props = live.show(parent.SERVICE)
    remaining = (int(props["ActiveEnterTimestampMonotonic"]) + live._duration_us(props["RuntimeMaxUSec"])
                 - time.clock_gettime_ns(time.CLOCK_MONOTONIC) // 1000) / 1e6
    if remaining < 3720:
        raise RuntimeError("Service has insufficient remaining task lifetime")
    return manifest_path, proof


def terminal_task(manifest, owner):
    parent.terminal_owned(parent.Ops(), owner)
    command = manifest["command"]
    episode = Path(command[command.index("--output-dir") + 1])
    result = json.loads((episode / "result.json").read_text())
    cid = result.get("actor_container_id")
    if (not isinstance(cid, str) or re.fullmatch(r"[0-9a-f]{64}", cid) is None
            or cid != result.get("actor_returned_id")
            or not all(result.get("cleanup", {}).get(key) for key in
                       ("actor_removed", "host_relay_stopped", "telemetry_stopped"))):
        raise RuntimeError("Original task actor cleanup is unresolved")
    inspected = subprocess.run(["docker", "inspect", cid], capture_output=True, text=True, timeout=8)
    if inspected.returncode == 0 or "no such object" not in inspected.stderr.lower():
        raise RuntimeError("Original task actor is not confirmed absent")
    if ((episode / "private/relay/model.sock").exists()
            or (episode / "verifier_unresolved.json").exists() or (episode / "cleanup_unresolved.json").exists()):
        raise RuntimeError("Task verifier or actor cleanup is unresolved")
    with lease.LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(lease.STATE.read_text())
        saved_leases = [saved for saved in state["leases"] if saved.get("id") == manifest["id"]]
        if len(saved_leases) != 1 or saved_leases[0]["main_pid_at_launch"] != str(owner["main_pid"]):
            raise RuntimeError("Saved original task lease PID changed")
        state["active_lab_jobs"] = [x for x in state["active_lab_jobs"] if x["id"] != manifest["id"]]
        saved_leases[0]["ended_utc"] = datetime.now(timezone.utc).isoformat()
        lease.atomic_json(lease.STATE, state)
    return {"status": result["status"], "verification": result.get("verification"),
            "error": result.get("error"), "result_sha256": live.sha(episode / "result.json")}


def main():
    authorization = source_gate()
    prerequisite = ROOT / authorization["native18_cleanup_path"]
    if live.sha(prerequisite) != authorization["native18_cleanup_sha256"]:
        raise RuntimeError("Predecessor native18 cleanup changed")
    queue = json.loads((OUT / "prospective_queue_v1.json").read_text())["remaining_original_first24"]
    for row in queue:
        source_gate()
        manifest_path, proof = before_task(row, authorization)
        manifest = json.loads(manifest_path.read_text())
        artifact = Path(manifest["resource_request"]["artifact_root"])
        write(artifact / "parent_queue_attempt_v1.json", {"utc": datetime.now(timezone.utc).isoformat(), "task": row, "service": proof})
        command = ["/usr/bin/python3", str(ROOT / "grpo_workstation_lab/orchestration/lease_run_parallel_v1.py"), str(manifest_path)]
        launched = subprocess.run(command, capture_output=True, text=True, timeout=45)
        write(artifact / "parent_queue_launch_return_v1.json", {"command": command, "returncode": launched.returncode,
                                                              "stdout": launched.stdout, "stderr": launched.stderr})
        if launched.returncode:
            raise RuntimeError("Task lease launch failed; no retry")
        launch = json.loads((artifact / "launch.json").read_text())
        returned = json.loads(launched.stdout)
        if (launch.get("returncode") != 0 or launch.get("argv") != lease.systemd_command(manifest)
                or launch.get("source_sha256", {}).get(str(manifest_path.relative_to(ROOT))) != row["manifest_sha256"]
                or returned.get("id") != manifest["id"]):
            raise RuntimeError("Task manifest and original launch return differ")
        unit = f"grpo-lab-{manifest['id'].lower()}.service"
        invocation = parent._returned_invocation(unit, launch["stderr"])
        owner = parent.identity(parent.Ops(), unit, [manifest["command"][2:]], invocation=invocation)
        if str(owner["main_pid"]) != returned.get("main_pid_at_launch"):
            raise RuntimeError("Task original PID differs from its lease launch return")
        write(artifact / "parent_queue_owned_v1.json", owner)
        while live.show(unit)["ActiveState"] in {"active", "activating", "deactivating"}:
            time.sleep(1)
        result = terminal_task(manifest, owner)
        write(artifact / "parent_queue_terminal_v1.json", result)
    write(OUT / "queue_exhausted_v1.json", {"status": "frozen_queue_attempted_once", "tasks": len(queue)})


if __name__ == "__main__":
    main()
