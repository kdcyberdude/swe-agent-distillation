#!/usr/bin/python3
"""Parent-only NATURAL7 lease/support launch with a saved outer receipt."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import time


ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "grpo_workstation_lab"
OUT = LAB / "experiments/VLLM30V2NATURAL7"
UNIT = "grpo-lab-vllm30v2natural7.service"
INVOCATION = re.compile(r"invocation ID: ([0-9a-f]{32})")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def create_json(path: Path, data: dict) -> None:
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(raw)
        file.flush()
        os.fsync(file.fileno())


def update_json(path: Path, data: dict) -> None:
    temp = path.with_name(path.name + ".tmp")
    create_json(temp, data)
    os.replace(temp, path)


def decode_invocation(stderr: str) -> str:
    found = INVOCATION.findall(stderr)
    if len(found) != 1:
        raise RuntimeError("systemd-run did not return one invocation ID")
    return found[0]


class Ops:
    def run(self, command: list[str], timeout: int) -> subprocess.CompletedProcess:
        return subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              check=False, timeout=timeout)

    def show(self, unit: str) -> dict[str, str]:
        command = ["systemctl", "--user", "show", unit,
                   "-p", "ActiveState", "-p", "InvocationID", "-p", "MainPID",
                   "-p", "ControlGroup"]
        result = self.run(command, 5)
        if result.returncode:
            raise RuntimeError(f"cannot inspect exact unit {unit}: {result.stderr}")
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def unit_identity(ops: Ops, unit: str, invocation: str, pid: int | None = None) -> dict:
    properties = ops.show(unit)
    current_pid = int(properties.get("MainPID", "0"))
    cgroup = properties.get("ControlGroup", "")
    if (properties.get("ActiveState") not in ("active", "activating") or
            properties.get("InvocationID") != invocation or
            current_pid <= 1 or (pid is not None and current_pid != pid) or
            unit not in Path(cgroup).parts):
        raise RuntimeError(f"exact unit identity differs: {unit}")
    return {"unit": unit, "invocation_id": invocation, "main_pid": current_pid,
            "cgroup": cgroup}


def stop_owned(ops: Ops, ownership: dict, timeout: int) -> str:
    unit, invocation = ownership["unit"], ownership["invocation_id"]
    current = ops.show(unit)
    if current.get("ActiveState") not in ("active", "activating"):
        return "already_terminal"
    unit_identity(ops, unit, invocation, ownership["main_pid"])
    result = ops.run(["systemctl", "--user", "stop", unit], timeout)
    if result.returncode:
        raise RuntimeError(f"exact owned stop failed: {unit}: {result.stderr}")
    after = ops.show(unit)
    if after.get("ActiveState") in ("active", "activating"):
        raise RuntimeError(f"exact owned unit remains active after stop: {unit}")
    return "stopped_exact"


def preflight() -> tuple[dict, dict]:
    info = OUT.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or
            stat.S_IMODE(info.st_mode) != 0o700):
        raise RuntimeError("NATURAL7 artifact root must be private and owned")
    for name in ("lease_invocation.json", "launch.json", "parent_support_launch.json"):
        if (OUT / name).exists():
            raise RuntimeError(f"NATURAL7 launch already started: {name}")
    manifest = json.loads((OUT / "manifest.json").read_text())
    plan = json.loads((OUT / "external_controls_plan.json").read_text())
    lease_command = ["/usr/bin/python3", "grpo_workstation_lab/orchestration/lease_run.py",
                     "grpo_workstation_lab/experiments/VLLM30V2NATURAL7/manifest.json"]
    parent_command = ["/usr/bin/python3",
                      "grpo_workstation_lab/orchestration/vllm30_v2_natural7_parent_launch_v1.py",
                      "--execute"]
    if (manifest.get("id") != "VLLM30V2NATURAL7" or
            manifest.get("resource_request", {}).get("artifact_root") != str(OUT) or
            manifest["resource_request"].get("timeout_seconds") != 900 or
            manifest["resource_request"].get("timeout_stop_seconds") != 90 or
            plan.get("manifest_sha256") != sha(OUT / "manifest.json") or
            plan.get("lease_source_sha256") != sha(LAB / "orchestration/lease_run.py") or
            plan.get("parent_launch_helper_source_sha256") != sha(Path(__file__)) or
            plan.get("parent_launch_command") != parent_command or
            plan.get("lease_command") != lease_command or
            plan.get("gpu_command") != manifest.get("command") or
            any(not isinstance(plan.get(key), list)
                for key in ("monitor_command", "telemetry_command"))):
        raise RuntimeError("NATURAL7 parent launch control differs")
    return manifest, plan


def launch_sequence(manifest: dict, plan: dict, ops: Ops, artifact: Path) -> dict:
    receipt_path = artifact / "lease_invocation.json"
    support_path = artifact / "parent_support_launch.json"
    lease_command = plan["lease_command"]
    lease = ops.run(lease_command, 60)
    outer = {"argv": lease_command, "stdout": lease.stdout,
             "stderr": lease.stderr, "returncode": lease.returncode}
    create_json(receipt_path, outer)  # Must precede either support unit.
    launched = json.loads((artifact / "launch.json").read_text())
    if (lease.returncode != 0 or launched.get("returncode") != 0 or
            launched.get("argv") != plan["gpu_systemd_command"] or
            launched.get("source_sha256", {}).get(
                "grpo_workstation_lab/experiments/VLLM30V2NATURAL7/manifest.json")
            != sha(artifact / "manifest.json")):
        raise RuntimeError("shared lease launcher receipt differs")
    row = json.loads(lease.stdout.strip())
    unit = f"grpo-lab-{manifest['id'].lower()}.service"
    if (row.get("id") != manifest["id"] or row.get("unit") != unit or
            row.get("artifact_root") != str(artifact) or
            row.get("gpu_uuids") != manifest["resource_request"]["gpu_uuids"] or
            row.get("timeout_seconds") != 900):
        raise RuntimeError("shared lease identity differs")
    owned_gpu = unit_identity(ops, unit, decode_invocation(launched["stderr"]),
                              int(row["main_pid_at_launch"]))
    state = {"status": "launching_support", "gpu": owned_gpu,
             "lease_invocation_sha256": sha(receipt_path), "support": {}}
    update_json(support_path, state)
    owned_support = []
    try:
        for kind in ("monitor", "telemetry"):
            command = plan[f"{kind}_command"]
            expected_unit = f"grpo-lab-vllm30v2natural7-{kind}.service"
            if command[:3] != ["systemd-run", "--user", f"--unit={expected_unit}"]:
                raise RuntimeError(f"{kind} unit command differs")
            result = ops.run(command, 15)
            state["support"][kind] = {"argv": command, "stdout": result.stdout,
                                       "stderr": result.stderr,
                                       "returncode": result.returncode}
            update_json(support_path, state)
            if result.returncode:
                raise RuntimeError(f"{kind} launch failed")
            invocation = decode_invocation(result.stderr)
            for attempt in range(6):
                try:
                    owned = unit_identity(ops, expected_unit, invocation)
                    break
                except RuntimeError:
                    if attempt == 5:
                        raise
                    time.sleep(0.2)
            owned_support.append(owned)
            state["support"][kind]["identity"] = owned
            update_json(support_path, state)
        for attempt in range(8):
            for owned in owned_support:
                unit_identity(ops, owned["unit"], owned["invocation_id"], owned["main_pid"])
            if attempt != 7:
                time.sleep(0.25)
        state["status"] = "supports_active"
        update_json(support_path, state)
        return state
    except Exception as error:
        state["status"] = "support_failure"
        state["failure"] = f"{type(error).__name__}: {error}"
        for owned in reversed(owned_support):
            try:
                state.setdefault("cleanup", {})[owned["unit"]] = stop_owned(ops, owned, 20)
            except Exception as cleanup_error:
                state.setdefault("cleanup_errors", []).append(str(cleanup_error))
        try:
            state.setdefault("cleanup", {})[unit] = stop_owned(ops, owned_gpu, 100)
        except Exception as cleanup_error:
            state.setdefault("cleanup_errors", []).append(str(cleanup_error))
        update_json(support_path, state)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    manifest, plan = preflight()
    if args.dry_run:
        print(json.dumps({"status": "cpu_preflight_only", "id": manifest["id"],
                          "lease_command": plan["lease_command"],
                          "support_order": ["monitor", "telemetry"],
                          "outer_receipt_before_support": True}, sort_keys=True))
        return
    state = launch_sequence(manifest, plan, Ops(), OUT)
    print(json.dumps({"status": state["status"], "gpu": state["gpu"]}, sort_keys=True))


if __name__ == "__main__":
    main()
