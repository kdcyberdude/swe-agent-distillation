"""Parent-only terminal accounting for an existing reviewed FP8 screen attempt."""

import argparse
import json
import re
import socket
import subprocess
from datetime import datetime, timezone

import agentic_fp8_screen_channel_v2 as screen


def command(argv):
    return subprocess.run(argv, capture_output=True, text=True, check=True).stdout.strip()


def audit(index):
    task, manifest, artifact, episode, run_id = screen.paths(index)
    outcome = screen.verified_outcome(index)
    if outcome is None:
        raise RuntimeError("No qualified terminal outcome")
    state = json.loads(screen.task4.previous.prior.base.STATE.read_text())
    lease = next(row for row in state["leases"] if row["id"] == run_id)
    unit = lease["unit"]
    fields = dict(line.split("=", 1) for line in command([
        "systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "MainPID",
        "-p", "ExecMainStatus", "-p", "ControlGroup", "-p", "InvocationID"]).splitlines())
    apps = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"]).splitlines()
    docker = command(["docker", "ps", "--format", "{{.ID}} {{.Names}}"]).splitlines()
    if (state["active_lab_jobs"] or fields["ActiveState"] != "inactive" or
            fields["MainPID"] != "0" or fields["ControlGroup"] or
            fields["ExecMainStatus"] != "0" or docker or
            any(row.split(",")[0].strip() in screen.GPU_UUIDS for row in apps)):
        raise RuntimeError("Terminal accounting requires reconciled unit/GPU/Docker cleanup")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 8036))
    receipt = json.loads((artifact / "receipt.json").read_text())
    result = json.loads((episode / "result.json").read_text())
    launch = json.loads((artifact / "launch.json").read_text())
    if receipt["monitor_faults"]:
        raise RuntimeError("Resource-monitor fault needs separate adjudication")
    invocation = re.search(r"invocation ID: ([0-9a-f]{32})", launch["stderr"])
    if invocation is None:
        raise RuntimeError("Original invocation receipt missing")
    telemetry = [json.loads(line) for line in (artifact / "telemetry.jsonl").read_text().splitlines()]
    calls = [json.loads(line) for line in (episode / "llm_requests.jsonl").read_text().splitlines()]
    completed = [row for row in calls if row["event"] == "model_call_completed"]
    usage = {key: sum((row.get("usage") or {}).get(key, 0) or 0 for row in completed)
             for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    usage["peak_prompt_tokens"] = max((row.get("usage") or {}).get("prompt_tokens", 0) or 0 for row in completed)
    usage["reasoning_tokens"] = sum(((row.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0 for row in completed)
    reserved = (datetime.fromisoformat(lease["ended_utc"]) - datetime.fromisoformat(lease["started_utc"])).total_seconds()
    baseline = next(row for row in screen.cohort()["agentic_baseline_48"] if row["instance_id"] == task)
    baseline_path = screen.ROOT / baseline["result_path"]
    saved = json.loads(baseline_path.read_text())
    outcomes = [screen.verified_outcome(i) for i in range(1, 25)]
    terminal = [row for row in outcomes if row is not None]
    paths = [manifest, artifact / "receipt.json", episode / "result.json",
             artifact / "telemetry.jsonl", artifact / "launch.json",
             artifact / "parent_admission.json", episode / "llm_requests.jsonl", baseline_path]
    summary = {
        "schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id, "canonical_task_number": json.loads((screen.ROOT / "benchmarks/task_ids.json").read_text()).index(task) + 1,
        "instance_id": task, "original_unit_invocation": invocation.group(1),
        "original_main_pid": int(lease["main_pid_at_launch"]),
        "validated_outcome": outcome, "verification": result["verification"],
        "model_calls": result["model_calls"], "completed_call_rows": len(completed),
        "model_call_errors": sum(bool(row.get("error")) for row in completed),
        "length_capped_calls": sum((row.get("response") or {}).get("finish_reason") == "length" for row in completed),
        "token_usage": usage, "wrapper_elapsed_seconds": receipt["elapsed_seconds"],
        "lease_reserved_seconds_through_reconciliation": reserved,
        "reserved_rtx4090_gpu_seconds": reserved * 3,
        "reservation_note": "Scheduler end is a later observation, not process exit; wrapper elapsed is separate.",
        "telemetry_rows": len(telemetry), "sampled_unit_swap_bytes_max": max(row["unit_swap_bytes"] for row in telemetry),
        "min_host_memavailable_gib": min(row["host"]["MemAvailable_kib"] for row in telemetry) / 1024**2,
        "gpu_memory_used_mib_sampled_peaks": {str(i): max(int(g["used_mib"]) for row in telemetry for g in row["gpus"] if int(g["index"]) == i) for i in (2, 3, 4)},
        "cleanup_state": receipt["cleanup_state"], "remaining_owned_container_ids": receipt["remaining_owned_container_ids"],
        "selected_gpu_compute_clear": True, "port8036_bind_free": True,
        "docker_running": docker, "shared_active_jobs": [], "terminal_unit_properties": fields,
        "screen_progress": {"completed": len(terminal), "resolved": sum(row["resolved"] for row in terminal),
                            "failed": sum(not row["resolved"] for row in terminal), "unattempted": 24 - len(terminal)},
        "baseline_outcome": {"resolved": saved["verification"]["resolved"], "elapsed_seconds": saved["elapsed_seconds"], "model_calls": saved["model_calls"]},
        "comparison_note": "Historical BF16 wall caps, serving defaults and GPU conditions are unmatched; no intrinsic quantization quality or speed conclusion.",
        "source_sha256": {str(path.relative_to(screen.ROOT)): screen.sha(path) for path in paths},
    }
    path = artifact / "parent_terminal_summary_v1.json"
    with path.open("x") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"artifact": str(path), "sha256": screen.sha(path),
                      "outcome": outcome, "progress": summary["screen_progress"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, required=True)
    audit(parser.parse_args().index)
