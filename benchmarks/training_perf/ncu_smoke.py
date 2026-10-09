"""One warmed fill kernel for a bounded Nsight Compute byte-counter diagnostic."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "scope": "Counter-access diagnostic; replayed kernel timing is not training performance",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "driver": Path("/proc/driver/nvidia/version").read_text(),
        "capabilities": {},
    }
    for name in ("profiler-device", "profiler-context", "trace-device"):
        capability = Path("/proc/driver/nvidia/capabilities") / name
        fields = dict(line.split(": ", 1) for line in capability.read_text().splitlines())
        node = "/dev/nvidia-caps/nvidia-cap" + fields["DeviceFileMinor"]
        report["capabilities"][name] = {
            "proc": fields, "node": node, "readable": os.access(node, os.R_OK),
            "acl": subprocess.check_output(["getfacl", "-p", node], text=True),
        }
    path = args.output / "ncu-smoke.json"
    with path.open("x") as handle:
        handle.write(json.dumps(report, indent=2) + "\n")
    try:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("The launcher must expose exactly one allocated GPU")
        torch.set_num_threads(4)
        properties = torch.cuda.get_device_properties(0)
        report["gpu"] = {"name": properties.name, "uuid": str(properties.uuid),
                         "compute_capability": [properties.major, properties.minor]}
        elements = 64 * 1024 * 1024
        tensor = torch.empty(elements, device="cuda", dtype=torch.float32)
        tensor.fill_(0)
        torch.cuda.synchronize()
        report["logical_write_bytes"] = tensor.numel() * tensor.element_size()
        report["measurement_note"] = "Logical payload differs from DRAM traffic because of caches/writeback"
        torch.cuda.profiler.start()
        try:
            tensor.fill_(1)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        report["result_verified"] = bool((tensor == 1).all().item())
        if not report["result_verified"]:
            raise RuntimeError("Fill kernel output verification failed")
        report["status"] = "kernel_completed"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
