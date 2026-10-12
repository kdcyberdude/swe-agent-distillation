"""Record PCIe negotiation and error-counter changes during the existing calibration."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import pynvml as nvml
from run import ROOT, PYTHON, UUIDS


def snapshot():
    devices = []
    for index in range(nvml.nvmlDeviceGetCount()):
        handle = nvml.nvmlDeviceGetHandleByIndex(index)
        bus = nvml.nvmlDeviceGetPciInfo(handle).busId
        if isinstance(bus, bytes):
            bus = bus.decode()
        domain, number, slot = bus.lower().split(":")
        device = Path("/sys/bus/pci/devices") / f"{int(domain,16):04x}:{number}:{slot}"
        paths = []
        for node in (device.resolve(), *device.resolve().parents):
            if not (node / "vendor").exists():
                continue
            data = {"pci": node.name}
            for attribute in ("current_link_speed", "current_link_width", "max_link_speed", "max_link_width",
                              "aer_dev_correctable", "aer_dev_nonfatal", "aer_dev_fatal",
                              "aer_rootport_total_err_cor", "aer_rootport_total_err_nonfatal", "aer_rootport_total_err_fatal"):
                try:
                    data[attribute] = (node / attribute).read_text().strip()
                except (FileNotFoundError, PermissionError):
                    pass
            paths.append(data)
        try:
            replay = nvml.nvmlDeviceGetPcieReplayCounter(handle)
        except nvml.NVMLError:
            replay = None
        devices.append({"index": index, "uuid": nvml.nvmlDeviceGetUUID(handle), "path": paths,
                        "replay_counter": replay,
                        "active_generation": nvml.nvmlDeviceGetCurrPcieLinkGeneration(handle),
                        "active_width": nvml.nvmlDeviceGetCurrPcieLinkWidth(handle)})
    return {"utc": datetime.now(timezone.utc).isoformat(), "gpus": devices}


def error_counts(row):
    values = {}
    for device in row["path"]:
        for attribute, text in device.items():
            if not attribute.startswith("aer_"):
                continue
            for line in text.splitlines():
                parts = line.split()
                name, value = (parts[0], parts[1]) if len(parts) == 2 else ("total", parts[0])
                values[f"{device['pci']}/{attribute}/{name}"] = int(value)
    if row["replay_counter"] is not None:
        values["nvml_replay_counter"] = row["replay_counter"]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    if not args.label.replace("_", "").replace("-", "").isalnum():
        parser.error("Use a fresh simple label")
    output = ROOT / "benchmarks/results/gpu_setup" / args.label
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    with (output.parent / "benchmark.lock").open("a") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"], text=True)
        if any(uuid in owners for uuid in UUIDS):
            raise RuntimeError("Selected GPU has another compute owner")
        output.mkdir(exist_ok=False)
        nvml.nvmlInit()
        try:
            before = snapshot()
            samples, receipts = [], []
            for gpu, uuid in enumerate(UUIDS):
                env["CUDA_VISIBLE_DEVICES"] = uuid
                command = [str(PYTHON), str(Path(__file__).with_name("compute.py")),
                           "--output", str(output / f"calibration-gpu{gpu}.json")]
                with (output / f"gpu{gpu}.log").open("w") as log:
                    process = subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    deadline = time.monotonic() + 120
                    try:
                        while process.poll() is None:
                            if time.monotonic() > deadline:
                                raise TimeoutError("PCIe health calibration exceeded its limit")
                            samples.append(snapshot())
                            time.sleep(0.2)
                    finally:
                        if process.poll() is None:
                            process.terminate()
                            process.wait(timeout=10)
                    receipts.append({"gpu": gpu, "command": command, "exit_code": process.returncode})
                    if process.returncode:
                        raise RuntimeError("Calibration failed; inspect " + str(output / f"gpu{gpu}.log"))
            after = snapshot()
        finally:
            nvml.nvmlShutdown()
        rows = []
        for first, last in zip(before["gpus"], after["gpus"]):
            initial, final = error_counts(first), error_counts(last)
            delta = {key: final[key] - value for key, value in initial.items() if key in final}
            active = [sample["gpus"][first["index"]] for sample in samples]
            rows.append({"gpu": first["index"], "uuid": first["uuid"], "load_tested": first["uuid"] in UUIDS,
                         "maximum_observed_generation": max(row["active_generation"] for row in active),
                         "minimum_observed_width": min(row["active_width"] for row in active),
                         "maximum_observed_width": max(row["active_width"] for row in active), "error_counter_deltas": delta})
        result = {"before": before, "after": after, "summary": rows, "samples": samples, "receipts": receipts,
                  "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "driver": Path("/proc/driver/nvidia/version").read_text(),
                  "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in (Path(__file__), Path(__file__).with_name("compute.py"))},
                  "scope": "Existing isolated compute/copy calibration on GPUs0–5; GPU6 observed without load",
                  "limitations": "Software-visible AER/replay counters can miss unreported errors; zero deltas do not certify cable signal integrity"}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
