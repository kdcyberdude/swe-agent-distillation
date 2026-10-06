"""Bounded exact-owned safety monitor for NATURAL17 six-rank replay."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/NATURAL17LEARNERREPLAY1"
UNIT = "grpo-lab-natural17learnerreplay1.service"
PLAN = OUT / "external_controls_plan.json"
sys.path.insert(0, str(LAB / "adapters"))
import natural17_learner_replay_v1 as candidate  # noqa: E402
sys.path.insert(0, str(LAB / "orchestration"))
from sample_resource import sample  # noqa: E402
from lease_run import systemd_command  # noqa: E402


def properties() -> dict:
    row = subprocess.run(["systemctl", "--user", "show", UNIT, "-p", "ActiveState",
                          "-p", "InvocationID", "-p", "ControlGroup", "-p", "MainPID",
                          "-p", "MemorySwapCurrent"], capture_output=True, text=True,
                         check=True, timeout=8)
    return dict(line.split("=", 1) for line in row.stdout.splitlines() if "=" in line)


def check_plan() -> tuple[dict, dict]:
    plan = json.loads(PLAN.read_text())
    manifest = json.loads(candidate.MANIFEST.read_text())
    if (plan.get("schema_version") != 1 or plan.get("unit") != UNIT
            or plan.get("manifest_sha256") != candidate.replay.file_sha(candidate.MANIFEST)
            or plan.get("monitor_sha256") != candidate.replay.file_sha(Path(__file__))
            or plan.get("sample_source_sha256") !=
                candidate.replay.file_sha(LAB / "orchestration/sample_resource.py")
            or plan.get("lease_source_sha256") !=
                candidate.replay.file_sha(LAB / "orchestration/lease_run.py")
            or plan.get("hard_cap_seconds") != 900
            or plan.get("load_no_progress_seconds") != 600
            or plan.get("forward_no_progress_seconds") != 120
            or manifest["resource_request"]["timeout_seconds"] != 900):
        raise RuntimeError("Frozen NATURAL17 external controls differ")
    candidate.validate_sources(manifest)
    return plan, manifest


def stop_exact(invocation: str, cgroup: str, reason: str) -> None:
    row = properties()
    if (row.get("ActiveState") != "active" or row.get("InvocationID") != invocation
            or row.get("ControlGroup") != cgroup):
        raise RuntimeError("Unit identity changed; refusing foreign stop")
    path = OUT / "monitor_stop_intent.json"
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump({"unit": UNIT, "invocation_id": invocation,
                   "control_group": cgroup, "reason": reason}, stream)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    row = properties()
    if (row.get("ActiveState") != "active" or row.get("InvocationID") != invocation
            or row.get("ControlGroup") != cgroup):
        raise RuntimeError("Unit identity changed after stop intent")
    subprocess.run(["systemctl", "--user", "stop", UNIT], check=True, timeout=90)


def selected_workers(uuids: set[str], cgroup: str) -> dict[str, int]:
    root = Path("/sys/fs/cgroup") / cgroup.lstrip("/")
    members = set()
    for folder in (root, *(p for p in root.rglob("*") if p.is_dir())):
        members.update(int(x) for x in (folder / "cgroup.procs").read_text().split())
    row = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                          "--format=csv,noheader"], capture_output=True, text=True,
                         check=True, timeout=8)
    seen = {}
    for line in row.stdout.splitlines():
        if not line.strip():
            continue
        uuid, pid = (x.strip() for x in line.split(",", 1))
        if uuid in uuids:
            if uuid in seen or int(pid) not in members:
                raise RuntimeError("Selected GPU has duplicate or foreign compute worker")
            seen[uuid] = int(pid)
    return seen


def gpu_free_gate(uuids: set[str]) -> None:
    row = subprocess.run(["nvidia-smi", "--query-gpu=uuid,memory.free",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True,
                         check=True, timeout=8)
    free = {}
    for line in row.stdout.splitlines():
        uuid, mib = (x.strip() for x in line.split(",", 1))
        if uuid in uuids:
            free[uuid] = int(mib)
    if set(free) != uuids or any(mib < 2048 for mib in free.values()):
        raise RuntimeError("Selected GPU physical free memory below 2 GiB")


def run() -> None:
    _, manifest = check_plan()
    launch = json.loads((OUT / "launch.json").read_text())
    if (launch.get("returncode") != 0 or launch.get("argv") != systemd_command(manifest)
            or launch.get("source_sha256", {}).get(
                "grpo_workstation_lab/adapters/natural17_learner_replay_v1.py") !=
                manifest["code_sha256"]["grpo_workstation_lab/adapters/natural17_learner_replay_v1.py"]
            or launch.get("source_sha256", {}).get(
                "grpo_workstation_lab/experiments/NATURAL17LEARNERREPLAY1/manifest.json") !=
                candidate.replay.file_sha(candidate.MANIFEST)):
        raise RuntimeError("Exact leased GPU launch/source snapshot differs")
    if (OUT / "monitor_stop_intent.json").exists():
        raise RuntimeError("Prior stop intent requires parent reconciliation")
    invocation = None
    cgroup = None
    started = time.monotonic()
    last_progress = started
    last_size = -1
    forward = False
    bound_workers = None
    uuids = set(manifest["resource_request"]["gpu_uuids"])
    while time.monotonic() - started < 900:
        row = properties()
        if row.get("ActiveState") not in {"active", "activating"}:
            if invocation is None:
                raise RuntimeError("Replay unit ended before monitor bound its invocation")
            if bound_workers is None:
                raise RuntimeError("Replay ended without exact six-GPU worker binding")
            summary_path = OUT / "replay.json"
            if not summary_path.is_file() or any(not (OUT / f"rank_{rank}.json").is_file()
                                                 for rank in range(6)):
                raise RuntimeError("Replay ended without all six rank results")
            summary = json.loads(summary_path.read_text())
            if summary.get("status") not in {"passed_bounded_replay", "failed_numerical_gate"}:
                raise RuntimeError("Replay terminal summary status differs")
            return
        if invocation is None:
            invocation, cgroup = row.get("InvocationID"), row.get("ControlGroup")
            if (not invocation or not cgroup or UNIT not in Path(cgroup).parts
                    or int(row.get("MainPID", "0")) <= 1):
                raise RuntimeError("Replay unit has no exact live identity")
        elif row.get("InvocationID") != invocation or row.get("ControlGroup") != cgroup:
            raise RuntimeError("Replay unit invocation/cgroup turnover")
        try:
            telemetry = sample(uuids, UNIT)
            workers = selected_workers(uuids, cgroup)
            gpu_free_gate(uuids)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            stop_exact(invocation, cgroup, f"resource_probe_failed:{type(error).__name__}")
            return
        if len(workers) == 6:
            if bound_workers is None:
                bound_workers = workers
                path = OUT / "monitor_worker_binding.json"
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "w") as stream:
                    json.dump({"unit": UNIT, "invocation_id": invocation,
                               "control_group": cgroup, "workers": workers}, stream)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            elif workers != bound_workers:
                stop_exact(invocation, cgroup, "selected_worker_turnover")
                return
        elif bound_workers is not None and workers:
            stop_exact(invocation, cgroup, "selected_worker_loss")
            return
        if (row.get("MemorySwapCurrent") not in {"0", "0B"}
                or telemetry["host_memory"]["MemAvailable_kib"] < 40 * 1024 * 1024
                or telemetry["disk_free_bytes"] < 100 * 1024**3):
            stop_exact(invocation, cgroup, "host_pressure_or_swap")
            return
        log = OUT / "unit.log"
        size = log.stat().st_size if log.exists() else 0
        if size != last_size:
            last_progress = time.monotonic()
            last_size = size
            # The root scorer writes this synchronized boundary immediately
            # before its full 1,485-token forward.
            if b'"phase": "before_full_forward"' in log.read_bytes()[-8192:]:
                forward = True
        if time.monotonic() - last_progress > (120 if forward else 600):
            stop_exact(invocation, cgroup, "forward_stall" if forward else "load_stall")
            return
        time.sleep(5)
    if invocation is not None:
        stop_exact(invocation, cgroup, "hard_cap")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan, _ = check_plan()
    if args.dry_run:
        print(json.dumps({"dry_run": True, "unit": UNIT,
                          "manifest_sha256": plan["manifest_sha256"]}))
    else:
        run()


if __name__ == "__main__":
    main()
