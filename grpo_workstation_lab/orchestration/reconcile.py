"""Reconcile lab leases with real systemd units; never relaunch automatically."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


LAB = Path(__file__).resolve().parents[1]
STATE = LAB / "orchestration/state.json"
LOCK = LAB / "orchestration/lease.lock"


def unit_status(unit: str) -> dict[str, str]:
    p = subprocess.run(
        ["systemctl", "--user", "show", unit, "-p", "ActiveState", "-p",
         "SubState", "-p", "MainPID", "-p", "Result", "-p", "MemoryPeak"],
        text=True, capture_output=True, check=False,
    )
    return dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", help="Stop only this lab job ID before reconciling")
    args = parser.parse_args()
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text())
        if args.stop:
            matched = [j for j in state["active_lab_jobs"] if j["id"] == args.stop]
            if len(matched) != 1:
                raise SystemExit(f"No unique active lab job {args.stop}")
            subprocess.run(["systemctl", "--user", "stop", matched[0]["unit"]], check=True)
        active = []
        for lease in state["leases"]:
            observed = unit_status(lease["unit"])
            lease["last_observed_utc"] = datetime.now(timezone.utc).isoformat()
            lease["observed_unit"] = observed
            if observed.get("ActiveState") in {"active", "activating"}:
                active.append(lease)
            elif "ended_utc" not in lease:
                lease["ended_utc"] = lease["last_observed_utc"]
                if observed.get("Result") != "success":
                    state["failures"].append({"id": lease["id"], "unit": lease["unit"],
                                              "observed": observed,
                                              "utc": lease["ended_utc"]})
                else:
                    state["completed_experiments"].append(lease["id"])
        state["active_lab_jobs"] = active
        for monitor in state.get("telemetry_units", []):
            observed = unit_status(monitor["unit"])
            monitor["last_observed_utc"] = datetime.now(timezone.utc).isoformat()
            monitor["observed_unit"] = observed
            heartbeat = Path(monitor["heartbeat_path"])
            if heartbeat.is_file():
                monitor["last_heartbeat"] = json.loads(heartbeat.read_text())
            if observed.get("ActiveState") not in {"active", "activating"} and "ended_utc" not in monitor:
                monitor["ended_utc"] = monitor["last_observed_utc"]
        temp = STATE.with_suffix(".json.tmp")
        temp.write_text(json.dumps(state, indent=2) + "\n")
        os.replace(temp, STATE)
        print(json.dumps({"active": [{"id": j["id"], "unit": j["unit"]} for j in active],
                          "failures": len(state["failures"]),
                          "completed": state["completed_experiments"]}))


if __name__ == "__main__":
    main()
