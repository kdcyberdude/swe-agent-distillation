"""Separate 32768 combined competition-arm accounting; historical counts unchanged."""

import argparse
from datetime import datetime, timezone
import json
import re
import socket
from pathlib import Path

import agentic_fp8_competition32k_v1 as screen
from agentic_screen_parent_audit_v1 import command


def outcome(index):
    try:
        return screen.verified_outcome(index), None
    except RuntimeError as exc:
        return None, str(exc)


def audit(index):
    task, manifest, artifact, episode, run_id = screen.paths(index)
    screen.manifest(index)
    receipt_path = artifact / "receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("No terminal wrapper receipt")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("manifest_sha256") != screen.sha(manifest) or
            receipt.get("cleanup_state") != "owned_containers_removed" or
            receipt.get("remaining_owned_container_ids")):
        raise RuntimeError("Receipt identity or owned cleanup unresolved")
    state = json.loads(screen.task4.previous.prior.base.STATE.read_text())
    lease = next(row for row in state["leases"] if row["id"] == run_id)
    fields = dict(line.split("=", 1) for line in command([
        "systemctl", "--user", "show", lease["unit"], "-p", "ActiveState",
        "-p", "MainPID", "-p", "ExecMainStatus", "-p", "ControlGroup",
        "-p", "InvocationID", "-p", "Result"]).splitlines())
    apps = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).splitlines()
    docker = command(["docker", "ps", "--format", "{{.ID}} {{.Names}}"]).splitlines()
    conflicts = [row for row in state["active_lab_jobs"] if set(row["gpu_uuids"]) & set(screen.GPU_UUIDS) or 8036 in row["ports"] or row["docker_slots"]]
    if (conflicts or "ended_utc" not in lease or
            fields["ActiveState"] not in {"inactive", "failed"} or
            fields["MainPID"] != "0" or fields["ControlGroup"] or docker or
            any(row.split(",")[0].strip() in screen.GPU_UUIDS for row in apps)):
        raise RuntimeError("Terminal unit/GPU/Docker/lease cleanup unresolved")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8036))
    launch = json.loads((artifact / "launch.json").read_text())
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    if invocation is None:
        raise RuntimeError("Original invocation receipt absent")
    verified, adjudication = outcome(index)
    if verified is not None and fields["ExecMainStatus"] != "0":
        raise RuntimeError("Verified result from failed unit")
    result_path = episode / "result.json"
    result = json.loads(result_path.read_text()) if result_path.exists() else None
    if result is not None and result.get("instance_id") != task:
        raise RuntimeError("Episode identity differs")
    telemetry = [json.loads(line) for line in (artifact / "telemetry.jsonl").read_text().splitlines()]
    calls_path = episode / "llm_requests.jsonl"
    calls = [json.loads(line) for line in calls_path.read_text().splitlines()] if calls_path.exists() else []
    completed = [row for row in calls if row["event"] == "model_call_completed"]
    classified = [outcome(i) for i in range(1, 25)]
    qualified = [row for row, _ in classified if row is not None]
    reserved = (datetime.fromisoformat(lease["ended_utc"]) - datetime.fromisoformat(lease["started_utc"])).total_seconds()
    paths = [Path(__file__), Path(screen.__file__),
             Path(__file__).with_name("agentic_screen_parent_audit_v1.py"),
             manifest, receipt_path, artifact / "launch.json",
             artifact / "parent_admission.json", artifact / "telemetry.jsonl"]
    paths.extend(p for p in (result_path, calls_path) if p.exists())
    summary = {
        "schema_version": 1, "combined_context_tokens": 32768, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id, "instance_id": task,
        "canonical_task_number": json.loads((screen.ROOT / "benchmarks/task_ids.json").read_text()).index(task) + 1,
        "original_unit_invocation": invocation.group(1), "original_main_pid": int(lease["main_pid_at_launch"]),
        "qualified_verifier_outcome": verified, "qualified_outcome_rejection": adjudication,
        "wrapper_status": receipt.get("status"), "wrapper_error": receipt.get("error"),
        "episode_status": result.get("status") if result else None,
        "episode_verification": result.get("verification") if result else None,
        "wrapper_elapsed_seconds": receipt.get("elapsed_seconds"),
        "task_started_utc": receipt.get("task_started_utc"), "finished_utc": receipt.get("finished_utc"),
        "lease_reserved_seconds_through_reconciliation": reserved,
        "reserved_rtx4090_gpu_seconds": reserved * 3,
        "reservation_note": "Scheduler end is a later observation, not process exit; wrapper elapsed is separate.",
        "completed_call_rows": len(completed), "model_call_errors": sum(bool(row.get("error")) for row in completed),
        "token_usage": {k: sum((row.get("usage") or {}).get(k, 0) or 0 for row in completed)
                        for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
        "telemetry_rows": len(telemetry), "sampled_unit_swap_bytes_max": max(row["unit_swap_bytes"] for row in telemetry),
        "gpu_memory_used_mib_sampled_peaks": {str(i): max(int(g["used_mib"]) for row in telemetry for g in row["gpus"] if int(g["index"]) == i) for i in (2, 3, 4)},
        "monitor_faults": receipt.get("monitor_faults"), "terminal_unit_properties": fields,
        "cleanup_state": receipt["cleanup_state"], "remaining_owned_container_ids": receipt.get("remaining_owned_container_ids"),
        "selected_gpu_compute_clear": True, "port8036_bind_free": True, "shared_active_jobs": state["active_lab_jobs"],
        "screen_progress": {"qualified_verifier_results": len(qualified),
                            "resolved": sum(row["resolved"] for row in qualified),
                            "verifier_failed": sum(not row["resolved"] for row in qualified),
                            "requires_adjudication": [{"index": i, "reason": error}
                                for i, (_, error) in enumerate(classified, 1) if error]},
        "interpretation": "Disjoint primary GPU work may coexist after exact screen GPU/port/Docker cleanup. An unqualified terminal attempt is not an observed verifier false; collected unit default fields are not original exit proof. Preserve raw failures and unmatched historical controls.",
        "source_sha256": {str(p.relative_to(screen.ROOT)): screen.sha(p) for p in paths},
    }
    path = artifact / "parent_terminal_summary_v1.json"
    with path.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"artifact": str(path), "sha256": screen.sha(path),
                      "qualified_outcome": verified, "progress": summary["screen_progress"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    audit(parser.parse_args().index)
