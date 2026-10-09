"""Sideband hardware activity capture for an already running six-GPU benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--label", default="hardware-metrics")
    args = parser.parse_args()
    directory = args.run.resolve()
    launch = json.loads((directory / "launch.json").read_text())
    if launch["physical_indices"] != [0, 1, 2, 3, 4, 5] or (directory / "receipt.json").exists():
        raise ValueError("Requires an active six-GPU training benchmark")
    if not args.label.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use a simple capture label")
    output = directory / args.label
    output.mkdir(exist_ok=False)
    nsys = "/usr/local/cuda-13/bin/nsys"
    groups = {"5090": ["0", "1", "5"], "4090": ["2", "3", "4"]}
    sessions = []
    receipt = {"groups": groups, "report_directory": str(output),
               "scope": "Sideband observed hardware activity during a running SFT diagnostic; broad capture window, not exact phase GB/s or MFU",
               "started_utc": datetime.now(timezone.utc).isoformat(), "frequency_hz": 100,
               "sampling_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        for model, devices in groups.items():
            name = "TrainingPerf" + directory.name.replace("_", "") + model
            with (output / f"{model}-start.log").open("w") as log:
                subprocess.run([nsys, "start", "--session-new=" + name, "--sample=none", "--cpuctxsw=none",
                    "--gpu-metrics-devices=" + ",".join(devices), "--gpu-metrics-set=" + ("gb20x" if model == "5090" else "ad10x"),
                    "--gpu-metrics-frequency=100", "--export=sqlite", "--output=" + str(output / model)],
                    stdout=log, stderr=subprocess.STDOUT, check=True)
            sessions.append(name)
        deadline = time.monotonic() + args.seconds
        while time.monotonic() < deadline and not (directory / "receipt.json").exists():
            time.sleep(.5)
    finally:
        receipt["stop_codes"] = {}
        for name in sessions:
            with (output / f"{name[-4:]}-stop.log").open("w") as log:
                result = subprocess.run([nsys, "stop", "--session=" + name], stdout=log, stderr=subprocess.STDOUT)
                receipt["stop_codes"][name] = result.returncode
        receipt["stopped_utc"] = datetime.now(timezone.utc).isoformat()
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    sys.path.insert(0, str(ROOT / "benchmarks/gpu_setup"))
    from summarize_current_metrics import summarize
    summarize(output)
    print(output / "summary.json")


if __name__ == "__main__":
    main()
