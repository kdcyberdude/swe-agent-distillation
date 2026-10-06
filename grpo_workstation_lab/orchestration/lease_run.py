"""Small persistent lease launcher for bounded local systemd experiments.

The manifest is the resolved command and resource request. This launcher never
resumes a run on its own; it reconciles existing units before making a lease.
"""

from __future__ import annotations

import argparse
import ast
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


LAB = Path(__file__).resolve().parents[1]
STATE = LAB / "orchestration/state.json"
LOCK = LAB / "orchestration/lease.lock"
ROOT = LAB.parent
LOCAL_SOURCE_DIRS = (LAB / "adapters", ROOT / "benchmarks")
MAX_SOURCE_BYTES = 1024 * 1024
EXCLUDED_SOURCE_PARTS = {"models", ".venv", "venv", "site-packages"}


def call(argv: list[str]) -> str:
    return subprocess.run(argv, text=True, capture_output=True, check=True).stdout.strip()


def unit_state(unit: str) -> tuple[str, str]:
    p = subprocess.run(
        ["systemctl", "--user", "show", unit, "-p", "ActiveState", "-p", "MainPID"],
        text=True, capture_output=True, check=False,
    )
    fields = dict(line.split("=", 1) for line in p.stdout.splitlines() if "=" in line)
    return fields.get("ActiveState", "unknown"), fields.get("MainPID", "0")


def atomic_json(path: Path, obj: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(temp, path)


def snapshot_code(manifest_path: Path, manifest_bytes: bytes, command: list[str], artifact: Path) -> dict[str, str]:
    """Archive the manifest, entry script, and direct local imports before admission."""
    manifest_path = manifest_path.resolve()
    if not manifest_path.is_relative_to(ROOT):
        raise RuntimeError(f"Manifest is not a local file: {manifest_path}")
    entries = [Path(arg).resolve() for arg in command if arg.endswith(".py")]
    if not entries:
        raise RuntimeError("Command has no Python entry script to snapshot")
    entry = entries[0]
    if (not entry.is_file() or not entry.is_relative_to(ROOT)
            or EXCLUDED_SOURCE_PARTS.intersection(entry.relative_to(ROOT).parts)):
        raise RuntimeError(f"Python entry script is not a local file: {entry}")

    sources = {entry: entry.read_bytes()}
    if len(sources[entry]) > MAX_SOURCE_BYTES:
        raise RuntimeError(f"Python entry script exceeds snapshot limit: {entry}")
    for node in ast.walk(ast.parse(sources[entry], filename=str(entry))):
        if isinstance(node, ast.ImportFrom) and not node.level and node.module:
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        for module in modules:
            for directory in LOCAL_SOURCE_DIRS:
                candidate = (directory / f"{module.split('.')[0]}.py").resolve()
                if candidate.is_relative_to(directory) and candidate.is_file():
                    data = candidate.read_bytes()
                    if len(data) > MAX_SOURCE_BYTES:
                        raise RuntimeError(f"Local import exceeds snapshot limit: {candidate}")
                    sources[candidate] = data
                    break

    snapshot = artifact / "code_snapshot"
    snapshot.mkdir()  # Existing snapshots must never be overwritten.
    files = {manifest_path: manifest_bytes, **sources}
    hashes = {}
    for source, data in files.items():
        relative = source.relative_to(ROOT)
        target = snapshot / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o400)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    return hashes


def systemd_command(manifest: dict) -> list[str]:
    req = manifest["resource_request"]
    unit = f"grpo-lab-{manifest['id'].lower()}.service"
    log_path = Path(req["artifact_root"]) / "unit.log"
    argv = ["systemd-run", "--user", f"--unit={unit}",
            f"--property=RuntimeMaxSec={req['timeout_seconds']}"]
    stop_timeout = req.get("timeout_stop_seconds")
    if stop_timeout is not None:
        if type(stop_timeout) is not int or not 1 <= stop_timeout <= 600:
            raise ValueError("timeout_stop_seconds must be an integer from 1 to 600")
        argv.append(f"--property=TimeoutStopSec={stop_timeout}")
    return [*argv, "--property=KillMode=control-group", "--property=Restart=no",
            f"--property=CPUQuota={req['cpu_threads'] * 100}%",
            f"--property=MemoryMax={int((req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib']) * 1024**3)}",
            "--property=MemorySwapMax=0",
            f"--property=StandardOutput=append:{log_path}",
            f"--property=StandardError=append:{log_path}",
            *manifest["command"]]


def launch(manifest_path: Path) -> None:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    req = manifest["resource_request"]
    argv = systemd_command(manifest)
    unit = f"grpo-lab-{manifest['id'].lower()}.service"
    artifact = Path(req["artifact_root"])
    artifact.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = json.loads(STATE.read_text())
        if any(j.get("id") == manifest["id"] for j in state["active_lab_jobs"]):
            raise RuntimeError("Job already has a lab lease; reconcile it before relaunch")
        if unit_state(unit)[0] in {"active", "activating"}:
            raise RuntimeError(f"Unit {unit} already running")
        if service := req.get("uses_live_service"):
            dependency = service.split()[0]
            if unit_state(dependency)[0] != "active":
                raise RuntimeError(f"Required live service {dependency} is not active")
        busy = []
        reserved_cpu = 0
        reserved_ram = 0
        reserved_docker = 0
        for lease in state["leases"]:
            if unit_state(lease["unit"])[0] in {"active", "activating"}:
                reserved_cpu += lease.get("cpu_threads", 0)
                reserved_ram += lease.get("host_ram_peak_gib_estimate", 0) + lease.get("host_ram_reserve_gib", 0)
                reserved_docker += lease.get("docker_slots", 0)
                if set(lease["gpu_uuids"]) & set(req["gpu_uuids"]):
                    busy.append(lease["unit"])
                if set(lease["ports"]) & set(req["ports"]):
                    busy.append(lease["unit"])
        if busy:
            raise RuntimeError(f"Conflicting live leases: {busy}")
        if reserved_cpu + req["cpu_threads"] > (os.cpu_count() or 1):
            raise RuntimeError("CPU thread lease budget exceeded")
        mem_total_gib = int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                                 if line.startswith("MemTotal:"))) / (1024**2)
        if (reserved_ram + req["host_ram_peak_gib_estimate"] + req["host_ram_reserve_gib"]
                > mem_total_gib - 32):
            raise RuntimeError("Host RAM lease budget exceeded")
        if reserved_docker + req["docker_slots"] > 1:
            raise RuntimeError("Initial measured Docker concurrency is capped at one")
        if any("torchrun" in part for part in manifest["command"]):
            if "CUDA_DEVICE_ORDER=PCI_BUS_ID" not in manifest["command"]:
                raise RuntimeError("torchrun GPU mapping requires CUDA_DEVICE_ORDER=PCI_BUS_ID")
            visible = "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, req["physical_gpu_indices"]))
            if visible not in manifest["command"]:
                raise RuntimeError("torchrun visible devices differ from leased physical indices")
        apps = call(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"])
        for line in apps.splitlines():
            if line.split(",")[0].strip() in req["gpu_uuids"]:
                raise RuntimeError(f"Requested GPU already has a compute process: {line}")
        listeners = call(["ss", "-ltnH"])
        for port in req["ports"]:
            if any(line.split()[3].endswith(f":{port}") for line in listeners.splitlines()):
                raise RuntimeError(f"Port {port} is already listening")
        free_gib = shutil.disk_usage(LAB).free / (1024**3)
        if free_gib < req["disk_free_min_gib"] + req["disk_output_quota_gib"]:
            raise RuntimeError(f"Insufficient disk headroom: {free_gib:.1f} GiB")
        per_gpu_peaks = req.get("per_gpu_peak_vram_gib_estimate_by_index")
        if per_gpu_peaks is None:
            per_gpu_peaks = [req["per_gpu_peak_vram_gib_estimate"]] * len(req["physical_gpu_indices"])
        if len(per_gpu_peaks) != len(req["physical_gpu_indices"]) or any(
                not isinstance(peak, (int, float)) or not math.isfinite(peak) or peak <= 0
                for peak in per_gpu_peaks):
            raise RuntimeError("Invalid per-GPU peak VRAM request")
        for gpu_index, peak_gib in zip(req["physical_gpu_indices"], per_gpu_peaks):
            row = call(["nvidia-smi", "-i", str(gpu_index),
                        "--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            free_gpu_gib = float(row) / 1024
            required_gib = peak_gib + req["per_gpu_reserve_gib"]
            if free_gpu_gib < required_gib:
                raise RuntimeError(f"GPU {gpu_index} has only {free_gpu_gib:.2f} GiB free; requires {required_gib:.2f} GiB")
        source_sha256 = snapshot_code(manifest_path, manifest_bytes, manifest["command"], artifact)
        result = subprocess.run(argv, text=True, capture_output=True, check=False)
        (artifact / "launch.json").write_text(json.dumps({
            "utc": datetime.now(timezone.utc).isoformat(), "argv": argv,
            "source_sha256": source_sha256,
            "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr,
        }, indent=2) + "\n")
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        active, pid = unit_state(unit)
        lease = {"id": manifest["id"], "unit": unit, "gpu_uuids": req["gpu_uuids"],
                 "ports": req["ports"], "artifact_root": str(artifact),
                 "cpu_threads": req["cpu_threads"],
                 "host_ram_peak_gib_estimate": req["host_ram_peak_gib_estimate"],
                 "host_ram_reserve_gib": req["host_ram_reserve_gib"],
                 "docker_slots": req["docker_slots"],
                 "started_utc": datetime.now(timezone.utc).isoformat(),
                 "state_at_launch": active, "main_pid_at_launch": pid,
                 "timeout_seconds": req["timeout_seconds"]}
        state["leases"].append(lease)
        state["active_lab_jobs"].append(lease)
        state["stage"] = "bounded_gpu_probe"
        atomic_json(STATE, state)
        print(json.dumps(lease))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    launch(args.manifest)
