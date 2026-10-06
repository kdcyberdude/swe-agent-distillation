"""Create exact service-invocation start/exit receipts around the frozen learner."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY5"
MANIFEST = OUT / "manifest.json"
INVOCATION = re.compile(r"[0-9a-f]{32}\Z")


def write_once(path: Path, payload: dict) -> None:
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(payload, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def self_identity() -> dict:
    invocation = os.environ.get("INVOCATION_ID", "")
    if not INVOCATION.fullmatch(invocation):
        raise RuntimeError("Missing exact systemd INVOCATION_ID")
    pid = os.getpid()
    stat = Path(f"/proc/{pid}/stat").read_text()
    ticks = int(stat.rpartition(")")[2].split()[19])
    cgroup = Path(f"/proc/{pid}/cgroup").read_text()
    if ticks <= 0 or "grpo-lab-natural17learnerreplay5.service" not in cgroup:
        raise RuntimeError("Main PID/start/cgroup identity unresolved")
    return {"invocation_id": invocation, "main_pid": pid,
            "main_pid_start_ticks": ticks, "cgroup_text": cgroup,
            "start_monotonic_ns": time.monotonic_ns()}


def run_child(command: list[str]) -> int:
    identity = self_identity()
    write_once(OUT / "main_start.json", identity)
    code = subprocess.run(command, check=False).returncode
    write_once(OUT / "main_exit.json", {**identity, "returncode": code,
               "exit_monotonic_ns": time.monotonic_ns()})
    return code


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    command = manifest["learner_command"]
    if (manifest.get("id") != "NATURAL17LEARNERREPLAY5"
            or manifest.get("optimizer_step") is not False
            or manifest.get("qualified_for_optimizer") is not False
            or not isinstance(command, list) or not command
            or command[0] != str(ROOT / "benchmarks/.venv/bin/torchrun")
            or command[-1] != str(OUT)
            or "--max-restarts=0" not in command):
        raise RuntimeError("Frozen no-update learner command differs")
    sys.exit(run_child(command))


if __name__ == "__main__":
    main()
