"""Collect the remaining stock615 kernel counters, then prepare the P2P fork."""
import os
from pathlib import Path
import subprocess

import driver_switch as switch
from summarize_counters import summarize


def main():
    switch.require(os.geteuid() == 0, "Run this maintenance step with sudo")
    data = switch.verified_stage()
    switch.baseline("stock615_pt")
    switch.baseline("stock615_pt_current", full=True)
    switch.require((switch.RESULTS / "stock615_pt_training/summary.json").is_file(),
                   "Complete the stock615 forward/backward control first")
    switch.require("615.71.09" in Path("/proc/driver/nvidia/version").read_text(),
                   "Boot stock615 before this step")
    stock = next(row for row in data["offline_built_modules"]["stock"]
                 if Path(row["path"]).stem == "nvidia")
    switch.require(Path("/sys/module/nvidia/srcversion").read_text().strip() == stock["srcversion"],
                   "The loaded core module is not the verified stock615 build")
    switch.require(switch.sha(Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").resolve())
                   == data["libcuda_preflight"]["stock_sha256"], "Expected stock615 libcuda")
    switch.idle_passthrough()
    scripts = Path(__file__).resolve().parent
    capture = switch.RESULTS / "counters-stock615_root"
    if not capture.exists():
        subprocess.run(["bash", str(scripts / "counters.sh"), "stock615_root"], check=True)
    summarize(capture)  # Reject failed or incomplete captures before changing the driver.
    subprocess.run(["/usr/bin/python3", str(scripts / "summarize_counters.py"), str(capture)], check=True)
    subprocess.run(["/usr/bin/python3", str(scripts / "driver_switch.py"), "patch615"], check=True)


if __name__ == "__main__":
    main()
