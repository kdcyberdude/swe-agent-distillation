"""Low-overhead, read-only telemetry and heartbeat for one leased lab unit."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


LAB = Path(__file__).resolve().parents[1]


def telemetry_request(folder: Path, manifest: dict) -> tuple[set[str], int | float]:
    """Resolve telemetry lease fields from the legacy or bound launch manifest."""
    controlled = manifest["resource_request"]
    if "gpu_uuids" in controlled and "timeout_seconds" in controlled:
        return set(controlled["gpu_uuids"]), controlled["timeout_seconds"]

    launch = json.loads((folder / "launch_manifest.json").read_text())
    if (launch.get("id") != manifest["id"]
            or launch.get("controlled_manifest_sha256")
            != hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest()):
        raise RuntimeError("Telemetry launch manifest identity differs")
    request = launch["resource_request"]
    if (Path(request["artifact_root"]).resolve() != folder.resolve()
            or request["physical_gpu_indices"] != controlled["physical_gpu_indices"]
            or ("gpu_uuids" in controlled
                and request["gpu_uuids"] != controlled["gpu_uuids"])
            or ("timeout_seconds" in controlled
                and request["timeout_seconds"] != controlled["timeout_seconds"])
            or request["timeout_seconds"] > controlled["timeout_seconds_max"]
            or len(request["gpu_uuids"]) != len(request["physical_gpu_indices"])
            or len(set(request["gpu_uuids"])) != len(request["gpu_uuids"])):
        raise RuntimeError("Telemetry launch resources differ from controlled manifest")
    return set(request["gpu_uuids"]), request["timeout_seconds"]


def command(argv: list[str]) -> str:
    return subprocess.run(argv, check=True, capture_output=True, text=True).stdout


def unit_fields(unit: str) -> dict[str, str]:
    output = command(["systemctl", "--user", "show", unit, "-p", "ActiveState",
                      "-p", "SubState", "-p", "MainPID", "-p", "MemoryCurrent",
                      "-p", "MemorySwapCurrent"])
    return dict(line.split("=", 1) for line in output.splitlines() if "=" in line)


def memory_fields() -> dict[str, int]:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in {"MemAvailable", "SwapFree", "SwapTotal"}:
            values[key + "_kib"] = int(rest.split()[0])
    return values


def sample(gpu_uuids: set[str], unit: str) -> dict:
    columns = ("index", "uuid", "memory.used", "utilization.gpu", "power.draw",
               "temperature.gpu")
    raw = command(["nvidia-smi", "--query-gpu=" + ",".join(columns),
                   "--format=csv,noheader,nounits"])
    cards = []
    for line in raw.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != len(columns) or parts[1] not in gpu_uuids:
            continue
        cards.append(dict(zip(columns, parts)))
    if {card["uuid"] for card in cards} != gpu_uuids:
        raise RuntimeError("Telemetry could not resolve every leased GPU UUID")
    return {"utc": datetime.now(timezone.utc).isoformat(), "unit": unit,
            "unit_state": unit_fields(unit), "gpu": cards,
            "host_memory": memory_fields(),
            "memory_pressure": Path("/proc/pressure/memory").read_text().strip(),
            "cpu_pressure": Path("/proc/pressure/cpu").read_text().strip(),
            "disk_free_bytes": shutil.disk_usage(LAB).free}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_id")
    parser.add_argument("--interval-seconds", type=float, default=10)
    args = parser.parse_args()
    if args.interval_seconds < 5:
        parser.error("sampling interval must be at least five seconds")
    folder = LAB / "experiments" / args.experiment_id
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["id"] != args.experiment_id:
        raise RuntimeError("Manifest identity differs")
    unit = "grpo-lab-" + args.experiment_id.lower() + ".service"
    uuids, timeout_seconds = telemetry_request(folder, manifest)
    deadline = time.monotonic() + timeout_seconds
    output = folder / "telemetry.jsonl"
    heartbeat = folder / "heartbeat.json"
    while time.monotonic() < deadline:
        row = sample(uuids, unit)
        with output.open("a") as file:
            file.write(json.dumps(row, separators=(",", ":")) + "\n")
        temporary = heartbeat.with_suffix(".json.tmp")
        temporary.write_text(json.dumps({"utc": row["utc"], "unit": unit,
                                         "state": row["unit_state"]["ActiveState"]}) + "\n")
        os.replace(temporary, heartbeat)
        if row["unit_state"]["ActiveState"] not in {"active", "activating"}:
            break
        time.sleep(args.interval_seconds)


if __name__ == "__main__":
    main()
