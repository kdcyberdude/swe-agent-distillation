#!/usr/bin/python3
"""Read-only, fail-closed terminal ownership gate for NATURAL13."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL13"
SERVICE = "grpo-lab-vllm30v2natural13.service"
ACTOR = "grpo-lab-vllm30v2natural13-actor.service"


def properties(unit: str) -> dict[str, str]:
    raw = subprocess.check_output([
        "systemctl", "--user", "show", unit, "-p", "ActiveState",
        "-p", "InvocationID", "-p", "MainPID", "-p", "ControlGroup"],
        text=True, timeout=5)
    return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)


def empty_cgroup(unit: str) -> bool:
    path = (Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice" /
            f"user@{os.getuid()}.service/app.slice" / unit / "cgroup.procs")
    return not path.exists() or not path.read_text().strip()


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
    return {"id": "VLLM30V2NATURAL13", "status": "owned_units_terminal",
            "service_invocation_id": binding["invocation_id"],
            "actor_launch_attempted": attempt.exists()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True)
    parser.parse_args()
    print(json.dumps(check(), sort_keys=True))


if __name__ == "__main__":
    main()
