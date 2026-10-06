#!/usr/bin/python3
"""Bounded, exact-unit safety monitor for VLLM30V2NATURAL0."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from stack_monitor import System as BaseSystem, atomic_json


LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "experiments/VLLM30V2NATURAL0"
UNIT = "grpo-lab-vllm30v2natural0.service"
UUIDS = (
    "GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4",
    "GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67",
    "GPU-1738707b-dfa6-96df-839a-a291d4272011",
)
INDICES = (0, 1, 5)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bound_launch() -> tuple[int, str]:
    manifest = json.loads((OUT / "manifest.json").read_text())
    plan = json.loads((OUT / "external_controls_plan.json").read_text())
    launched = json.loads((OUT / "launch.json").read_text())
    outer = json.loads((OUT / "lease_invocation.json").read_text())
    req = manifest["resource_request"]
    if (manifest.get("id") != "VLLM30V2NATURAL0" or
            req.get("gpu_uuids") != list(UUIDS) or
            req.get("physical_gpu_indices") != list(INDICES) or
            req.get("timeout_seconds") != 900 or
            req.get("ports") != [8023] or
            req.get("docker_slots") != 0 or
            req.get("cpu_threads") != 8 or
            req.get("host_ram_peak_gib_estimate") != 32 or
            req.get("host_ram_reserve_gib") != 32 or
            req.get("per_gpu_peak_vram_gib_estimate") != 27.5 or
            req.get("per_gpu_reserve_gib") != 2 or
            req.get("disk_free_min_gib") != 100 or
            req.get("disk_output_quota_gib") != 2 or
            Path(req.get("artifact_root", "")).resolve() != OUT.resolve() or
            plan.get("manifest_sha256") != sha(OUT / "manifest.json") or
            plan.get("monitor_source_sha256") != sha(Path(__file__)) or
            plan.get("telemetry_source_sha256") != sha(LAB / "orchestration/sample_resource.py") or
            plan.get("lease_source_sha256") != sha(LAB / "orchestration/lease_run.py") or
            plan.get("gpu_command") != manifest["command"] or
            outer.get("argv") != plan.get("lease_command") or
            outer.get("returncode") != 0):
        raise RuntimeError("frozen V2 natural controls differ")
    systemd = [
        "systemd-run", "--user", f"--unit={UNIT}",
        "--property=RuntimeMaxSec=900", "--property=KillMode=control-group",
        "--property=Restart=no", f"--property=CPUQuota={req['cpu_threads'] * 100}%",
        f"--property=MemoryMax={int((req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib']) * 1024**3)}",
        "--property=MemorySwapMax=0",
        f"--property=StandardOutput=append:{OUT / 'unit.log'}",
        f"--property=StandardError=append:{OUT / 'unit.log'}",
        *manifest["command"],
    ]
    if (plan.get("gpu_systemd_command") != systemd or
            launched.get("argv") != systemd or launched.get("returncode") != 0 or
            launched.get("source_sha256", {}).get(
                "grpo_workstation_lab/experiments/VLLM30V2NATURAL0/manifest.json")
            != sha(OUT / "manifest.json")):
        raise RuntimeError("resolved systemd command differs")
    lease = json.loads(outer["stdout"].strip())
    pid = int(lease["main_pid_at_launch"])
    if (lease.get("id") != "VLLM30V2NATURAL0" or lease.get("unit") != UNIT or
            lease.get("gpu_uuids") != list(UUIDS) or
            lease.get("artifact_root") != str(OUT) or
            lease.get("timeout_seconds") != 900 or pid <= 1):
        raise RuntimeError("lease receipt identity differs")
    return pid, sha(OUT / "manifest.json")


class System(BaseSystem):
    def __init__(self):
        super().__init__()
        self.unit = UNIT

    def properties(self) -> dict[str, str]:
        raw = subprocess.check_output([
            "systemctl", "--user", "show", UNIT, "-p", "ActiveState",
            "-p", "ControlGroup", "-p", "InvocationID", "-p", "MainPID"],
            text=True, timeout=5)
        return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)

    def free_and_processes(self, cgroup: str) -> tuple[dict[int, int], dict[str, list[dict]]]:
        raw = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=5)
        free = {}
        for line in raw.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 3:
                raise RuntimeError("malformed GPU free row")
            index, uuid, mib_text = fields
            index, mib = int(index), int(mib_text)
            if index in INDICES:
                if index in free:
                    raise RuntimeError("duplicate selected GPU")
                if uuid != UUIDS[INDICES.index(index)]:
                    raise RuntimeError("selected GPU index/UUID mapping differs")
                free[index] = mib
        if set(free) != set(INDICES):
            raise RuntimeError("selected GPU free rows missing")
        raw = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
            text=True, timeout=5)
        workers = {uuid: [] for uuid in UUIDS}
        for line in raw.splitlines():
            fields = [part.strip() for part in line.split(",")]
            if len(fields) != 2:
                raise RuntimeError("malformed GPU compute row")
            uuid, pid_text = fields
            if uuid not in workers:
                continue
            pid = int(pid_text)
            start = self.identity(pid, cgroup)
            if pid <= 1 or start is None:
                raise RuntimeError("unowned selected GPU compute process")
            workers[uuid].append({"pid": pid, "start_ticks": start})
        return free, workers


class Monitor:
    def __init__(self, system: System | None = None):
        self.system = system or System()
        self.receipts = OUT / "monitor_receipts"
        self.binding = None

    def record(self, name: str, **values) -> None:
        atomic_json(self.receipts / name, {"unit": UNIT,
                    "invocation_id": self.binding[0] if self.binding else None, **values})

    def stop(self, reason: str) -> None:
        if self.binding is None:
            raise RuntimeError("cannot stop without exact unit binding")
        path = self.receipts / "stop.json"
        if not path.exists():
            self.record("stop.json", reason=reason, status="intent")
        invocation, cgroup, pid, start = self.binding
        props = self.system.properties()
        if (props.get("ActiveState") != "active" or
                props.get("InvocationID") != invocation or
                props.get("ControlGroup") != cgroup or
                int(props.get("MainPID", "0")) != pid or
                self.system.identity(pid, cgroup) != start):
            raise RuntimeError("owned unit changed before stop")
        self.system.stop(invocation, cgroup)
        self.record("stop.json", reason=reason, status="stopped")

    def tick(self) -> bool:
        lease_pid, manifest_sha = bound_launch()
        props = self.system.properties()
        if props.get("ActiveState") != "active":
            return False
        cgroup = f"/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}"
        invocation = props.get("InvocationID")
        pid = int(props.get("MainPID", "0"))
        start = self.system.identity(pid, cgroup)
        if (props.get("ControlGroup") != cgroup or not invocation or
                pid != lease_pid or start is None):
            raise RuntimeError("live unit identity differs")
        binding = (invocation, cgroup, pid, start)
        unit_path = self.receipts / "unit.json"
        if self.binding is None:
            if unit_path.exists():
                prior = json.loads(unit_path.read_text())
                if any(prior.get(key) != expected for key, expected in (
                        ("unit", UNIT), ("invocation_id", invocation),
                        ("main_pid", pid), ("main_start_ticks", start),
                        ("cgroup", cgroup), ("manifest_sha256", manifest_sha))):
                    raise RuntimeError("persisted unit binding differs")
            self.binding = binding
            if not unit_path.exists():
                self.record("unit.json", main_pid=pid, main_start_ticks=start,
                            cgroup=cgroup, manifest_sha256=manifest_sha)
        elif self.binding != binding:
            raise RuntimeError("unit invocation/PID changed")
        stop_path = self.receipts / "stop.json"
        if stop_path.exists():
            pending = json.loads(stop_path.read_text())
            if pending.get("unit") != UNIT or pending.get("invocation_id") != invocation:
                raise RuntimeError("persisted stop belongs to another invocation")
            if pending.get("status") == "intent":
                self.stop(pending["reason"])
                return False
            if pending.get("status") == "stopped":
                return False
            raise RuntimeError("persisted stop status differs")
        reason = self.system.health(cgroup)
        if reason:
            self.stop(reason)
            return False
        free, workers = self.system.free_and_processes(cgroup)
        self.record("latest.json", monotonic_ns=time.monotonic_ns(),
                    selected_gpu_free_mib=free, selected_gpu_workers=workers)
        if any(value < 2048 for value in free.values()):
            self.stop("selected_gpu_free_below_2gib")
            return False
        if (OUT / "natural_join.json").exists():
            return False  # Parent validates result and stops its exact service.
        elapsed = time.monotonic() - start / os.sysconf("SC_CLK_TCK")
        if elapsed > 30:
            heartbeat = OUT / "heartbeat.json"
            if not heartbeat.is_file() or time.time() - heartbeat.stat().st_mtime > 20:
                self.stop("telemetry_heartbeat_missing")
                return False
        if elapsed > 895:
            self.stop("wall_cap_895s")
            return False
        return True

    def run(self) -> None:
        try:
            while self.tick():
                time.sleep(5)
        except BaseException as error:
            if self.binding is not None:
                self.stop(f"monitor_exception_{type(error).__name__}")
            raise


if __name__ == "__main__":
    Monitor().run()
