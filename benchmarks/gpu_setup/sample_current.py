"""Sideband GPU metrics around a live CURRENT accumulation phase.

Run while run_current.py owns the selected GPUs. This samples hardware without
injecting code into the benchmark workers. Separate sessions handle Ada and
Blackwell with the installed profiler's generation-specific metric sets.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from run import ROOT, UUIDS

NSYS = "/usr/local/cuda-13/bin/nsys"


def live(owner):
    pid = owner["main_pid"]
    path = Path(f"/proc/{pid}/cgroup")
    try:
        ticks = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19])
        return ticks == int(owner["main_start_ticks"]) and path.read_text().strip().endswith("/" + owner["unit"])
    except FileNotFoundError:
        return False


def audited(artifact):
    path = artifact / "unit.log"
    if not path.exists():
        return False
    return '"event": "actual_all_action_audit"' in path.read_text()


def selection(help_text, rows):
    ids = {bus.lower(): index for index, bus in re.findall(r"^\s*(\d+):.*?PCI\[([^]]+)\]", help_text, re.MULTILINE)}
    groups = {"5090": [], "4090": []}
    for line in rows.splitlines():
        uuid, bus, name = [field.strip() for field in line.split(",")]
        if uuid not in UUIDS:
            continue
        domain, number, slot = bus.lower().split(":")
        normalized = f"{int(domain,16):04x}:{number}:{slot}"
        groups["5090" if "5090" in name else "4090"].append(ids[normalized])
    if any(len(group) != 3 for group in groups.values()):
        raise ValueError("The six selected cards must be supported by the profiler")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--sudo-nsys", action="store_true", help="Use the limited stock595 v4 sudoers grant")
    parser.add_argument("--retry", action="store_true", help="Keep failed capture evidence and use a fresh output directory")
    args = parser.parse_args()
    directory = args.run.resolve()
    if args.sudo_nsys and directory not in [ROOT / "benchmarks/results/gpu_setup" / label
                                           for label in ("stock595_pt_current_v4", "stock595_pt_current_v5")]:
        parser.error("The limited sudo grant applies only to the stock595 v4/v5 baseline")
    profiler = ["/usr/bin/sudo", "-n", NSYS] if args.sudo_nsys else [NSYS]
    inputs = json.loads((directory / "inputs.json").read_text())
    artifact = Path(inputs["artifact"])
    owner = json.loads((artifact / "parent_owned_v1.json").read_text())
    if not live(owner):
        raise RuntimeError("CURRENT owner is no longer live; do not profile a finished run")
    if args.preflight:
        print("Live CURRENT owner verified; NVIDIA profiling access is required for hardware sampling")
        return
    suffix = "-retry-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") if args.retry else ""
    output = directory / ("hardware-metrics" + suffix)
    output.mkdir(exist_ok=False)
    report_directory = Path("/var/lib/gpu-setup-counters/stock595_pt_current_v4") if args.sudo_nsys else output
    help_text = subprocess.check_output(profiler + ["profile", "--gpu-metrics-devices=help"], text=True, stderr=subprocess.STDOUT)
    (output / "device-selection.txt").write_text(help_text)
    devices = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,pci.bus_id,name", "--format=csv,noheader"], text=True)
    groups = selection(help_text, devices)
    # Start after the actual all-action audit. Keep the original workers,
    # arithmetic, source receipts and owned lifetime unchanged.
    deadline = time.monotonic() + 10800
    while live(owner) and not audited(artifact):
        if time.monotonic() > deadline:
            raise TimeoutError("No audit marker before the original owned lifetime ended")
        time.sleep(1)
    if not live(owner) or list((artifact / "candidate/preclip").glob("preclip-rank*.json")):
        raise RuntimeError("The accumulation loop has already ended")
    sessions = []
    receipt = {"run": str(directory), "unit": owner["unit"], "groups": groups,
               "uid": os.geteuid(), "loaded_driver": Path("/proc/driver/nvidia/version").read_text(),
               "metric_configuration_sha256": {name: hashlib.sha256(Path(
                   "/opt/nvidia/nsight-systems/2025.6.3/target-linux-x64/GpuMetrics/" + config + ".config").read_bytes()).hexdigest()
                   for name, config in (("5090", "gb20x"), ("4090", "ad10x"))},
               "report_directory": str(report_directory),
               "sudo_grant": "stock595_pt_current_v4 exact profiler commands" if args.sudo_nsys else None,
               "started_utc": datetime.now(timezone.utc).isoformat(), "frequency_hz": 100,
               "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
               "sampling_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "scope": "Observed device metrics from collector start until the first preclip receipt; excludes earlier training and includes post-loop gradient checks",
               "limitation": "An observed phase window, not an exact full-loop or per-kernel instruction measurement; GPU5 includes desktop activity"}
    try:
        for name, group in groups.items():
            # The installed grant fixes the profiler session names and protected
            # output directory; the owner and receipt still identify the v5 replay.
            identity = "RESUMNATIVEK6UPDATEGPUSETUPSTOCK595PTCURRENTV4" if args.sudo_nsys else inputs["identity"]
            session = "GpuSetup" + identity + "G" + name
            with (output / (name + "-start.log")).open("w") as log:
                subprocess.run(profiler + ["start", "--session-new=" + session,
                                "--sample=none", "--cpuctxsw=none", "--gpu-metrics-devices=" + ",".join(group),
                                "--gpu-metrics-set=" + ("gb20x" if name == "5090" else "ad10x"),
                                "--gpu-metrics-frequency=100", "--export=sqlite", "--output=" + str(report_directory / name)],
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            sessions.append(session)
        print("Sampling the CURRENT accumulation phase on all six GPUs...", flush=True)
        while live(owner) and not list((artifact / "candidate/preclip").glob("preclip-rank*.json")):
            if time.monotonic() > deadline:
                raise TimeoutError("Hardware sampling exceeded the original owned lifetime")
            time.sleep(0.5)
        receipt["status"] = "capture_stopped_at_preclip" if live(owner) else "owner_terminal_during_capture"
    finally:
        receipt["stopped_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["stop_codes"] = {}
        for session in sessions:
            with (output / (session[-4:] + "-stop.log")).open("w") as log:
                result = subprocess.run(profiler + ["stop", "--session=" + session], stdout=log, stderr=subprocess.STDOUT)
                receipt["stop_codes"][session] = result.returncode
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if any(receipt["stop_codes"].values()):
        raise RuntimeError("A profiler stop failed; inspect the retained logs")
    print("Hardware samples saved in " + str(output))


if __name__ == "__main__":
    main()
