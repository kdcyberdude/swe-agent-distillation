"""Collect isolated fork counters, then prepare stock615 for the return control."""
import json
import os
from pathlib import Path
import subprocess

import driver_switch as switch
from summarize_counters import summarize


def main():
    switch.require(os.geteuid() == 0, "Run this maintenance step with sudo")
    data = switch.verified_stage()
    switch.baseline("patched615_pt")
    for label in ("patched615_pt_current", "patched615_pt_current_sys_v2", "patched615_pt_current_sys_disabled",
                  "patched615_pt_current_sys_disabled_return"):
        switch.baseline(label, full=True)
        directory = switch.RESULTS / label
        switch.require((directory / "summary.json").is_file(), "Training summary missing: " + label)
        capture = json.loads((directory / "hardware-metrics/receipt.json").read_text())
        switch.require(capture["status"] == "capture_stopped_at_preclip" and len(capture["stop_codes"]) == 2
                       and not any(capture["stop_codes"].values()), "Incomplete training counters: " + label)
    for label in ("patched615_pt_training_host_v2", "patched615_pt_training_sys", "patched615_pt_training_host_return"):
        switch.require((switch.RESULTS / label / "summary.json").is_file(),
                       "Complete the fixed-call control first: " + label)
    switch.require("615.71.09" in Path("/proc/driver/nvidia/version").read_text(),
                   "Boot the pinned fork before this step")
    core = next(row for row in data["offline_built_modules"]["patched"] if Path(row["path"]).stem == "nvidia")
    switch.require(Path("/sys/module/nvidia/srcversion").read_text().strip() == core["srcversion"],
                   "Loaded core is not the verified fork")
    switch.require(switch.sha(Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").resolve())
                   == data["libcuda_preflight"]["patched_sha256"], "Expected patched mixed-generation libcuda")
    switch.idle_passthrough()
    scripts = Path(__file__).resolve().parent
    capture = switch.RESULTS / "counters-patched615_ncu2026_3_1_user"
    if not capture.exists():
        capture = switch.RESULTS / "counters-patched615_root"
    if not capture.exists():
        subprocess.run(["bash", str(scripts / "counters.sh"), "patched615_root"], check=True)
    summarize(capture)  # A missing, failed or incomplete probe prevents restoration.
    subprocess.run(["/usr/bin/python3", str(scripts / "summarize_counters.py"), str(capture)], check=True)
    switch.idle_passthrough()
    subprocess.run(["/usr/bin/python3", str(scripts / "driver_switch.py"), "restore615"], check=True)


if __name__ == "__main__":
    main()
