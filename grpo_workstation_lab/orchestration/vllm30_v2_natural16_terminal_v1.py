#!/usr/bin/python3
"""Read-only, fail-closed terminal ownership gate for NATURAL16."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL16"
SERVICE = "grpo-lab-vllm30v2natural16.service"
ACTOR = "grpo-lab-vllm30v2natural16-actor.service"


def properties(unit: str) -> dict[str, str]:
    raw = subprocess.check_output([
        "systemctl", "--user", "show", unit, "-p", "ActiveState",
        "-p", "InvocationID", "-p", "MainPID", "-p", "ControlGroup",
        "-p", "Result"],
        text=True, timeout=5)
    return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)


def empty_cgroup(unit: str) -> bool:
    path = (Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice" /
            f"user@{os.getuid()}.service/app.slice" / unit / "cgroup.procs")
    return not path.exists() or not path.read_text().strip()


def original_pid_gone_or_reused(pid: int, start_ticks: int) -> bool:
    try:
        raw = (Path("/proc") / str(pid) / "stat").read_text()
    except FileNotFoundError:
        return True
    return int(raw.rsplit(") ", 1)[1].split()[19]) != start_ticks


def completed_capture(*, artifact: Path, receipts: Path, stop: dict,
                      actor: dict, cgroup_empty) -> None:
    """A successful stop must have a joined token and all-PP post witness."""
    if stop.get("reason") != "all_pp_post_attestation_complete":
        return
    launch = json.loads((receipts / "actor_launch.json").read_text())
    started = json.loads((artifact / "actor_start.json").read_text())
    terminal = json.loads((receipts / "actor_launch_terminal.json").read_text())
    joined_raw = (artifact / "natural_join.json").read_bytes()
    joined = json.loads(joined_raw)
    post = json.loads((artifact / "post_request_attestation.json").read_text())
    returned = re.findall(r"invocation ID: ([0-9a-f]{32})", terminal.get("stderr", ""))
    expected_group = (f"/user.slice/user-{os.getuid()}.slice/"
                      f"user@{os.getuid()}.service/app.slice/{ACTOR}")
    if (not isinstance(launch.get("actor_pid"), int) or
            not isinstance(launch.get("actor_start_ticks"), int) or
            launch.get("actor_cgroup") != expected_group or
            started.get("actor_invocation_id") != launch.get("actor_invocation_id") or
            started.get("actor_pid") != launch["actor_pid"] or
            terminal.get("returncode") != 0 or
            returned != [launch.get("actor_invocation_id")] or
            actor.get("InvocationID") not in ("", launch["actor_invocation_id"]) or
            actor.get("ActiveState") not in ("inactive", "not-found") or
            actor.get("ControlGroup") not in ("", expected_group) or
            int(actor.get("MainPID", "0")) != 0 or
            (actor.get("ActiveState") == "inactive" and actor.get("Result") != "success") or
            not cgroup_empty(ACTOR) or
            not original_pid_gone_or_reused(launch["actor_pid"], launch["actor_start_ticks"]) or
            (joined.get("result") or {}).get("status") != "complete_neutral_density" or
            post.get("status") != "all_pp_zero_adapter_join_pass" or
            post.get("natural_join_sha256") != hashlib.sha256(joined_raw).hexdigest() or
            post.get("all_pp_post_request_unchanged") is not True):
        raise ValueError("successful capture lacks bound terminal actor or post witness")


def check(*, artifact: Path = OUT, show=properties, cgroup_empty=empty_cgroup) -> dict:
    receipts = artifact / "monitor_receipts"
    binding = json.loads((receipts / "unit.json").read_text())
    if (binding.get("unit") != SERVICE or not binding.get("invocation_id") or
            not isinstance(binding.get("main_pid"), int)):
        raise ValueError("saved service binding missing")
    stop = json.loads((receipts / "stop.json").read_text())
    if (stop.get("status") != "stopped" or
            stop.get("invocation_id") != binding["invocation_id"]):
        raise ValueError("monitor has no exact terminal stop receipt")
    if (receipts / "actor_cleanup_unresolved.json").exists():
        raise ValueError("actor launch cleanup remains unresolved")
    service = show(SERVICE)
    actor = show(ACTOR)
    if (service.get("ActiveState") in ("active", "activating") or
            actor.get("ActiveState") in ("active", "activating") or
            not cgroup_empty(SERVICE) or not cgroup_empty(ACTOR)):
        raise ValueError("exact service or actor remains live")
    if (service.get("InvocationID") not in ("", binding["invocation_id"])):
        raise ValueError("service invocation changed after stop")
    attempt = receipts / "actor_launch_attempt.json"
    launch = receipts / "actor_launch.json"
    if attempt.exists():
        row = json.loads(attempt.read_text())
        if row.get("server_invocation_id") != binding["invocation_id"]:
            raise ValueError("actor attempt server binding differs")
        if launch.exists():
            owned = json.loads(launch.read_text())
            if (owned.get("server_invocation_id") != binding["invocation_id"] or
                    owned.get("actor_admission_sha256") != row.get("actor_admission_sha256") or
                    actor.get("InvocationID") not in ("", owned.get("actor_invocation_id"))):
                raise ValueError("actor launch receipt binding differs")
        else:
            recovery = json.loads((receipts / "actor_launch_recovery.json").read_text())
            if (recovery.get("status") != "returned_invocation_terminal" or
                    recovery.get("actor_invocation_id") != actor.get("InvocationID")):
                raise ValueError("attempted actor launch lacks exact reconciliation")
    elif launch.exists():
        raise ValueError("actor launch receipt without attempted launch")
    completed_capture(artifact=artifact, receipts=receipts, stop=stop,
                      actor=actor, cgroup_empty=cgroup_empty)
    return {"id": "VLLM30V2NATURAL16", "status": "owned_units_terminal",
            "service_invocation_id": binding["invocation_id"],
            "actor_launch_attempted": attempt.exists()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(check(), sort_keys=True))


if __name__ == "__main__":
    main()
