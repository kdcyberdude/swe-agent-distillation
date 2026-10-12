"""Reuse valid fork counters and copy retained crash records without switching drivers."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import driver_switch as switch
from run import UUIDS
from summarize_counters import summarize


def main():
    switch.require(os.geteuid() == 0, "Run the retained crash-record copy with sudo")
    capture = switch.RESULTS / "counters-patched615_ncu2026_3_1_user"
    if not capture.exists():
        capture = switch.RESULTS / "counters-patched615_root"
    reused = capture.exists()
    if reused:
        summarize(capture)
    else:
        owners = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid",
                                          "--format=csv,noheader"], text=True, timeout=15)
        switch.require(not any(uuid in owners for uuid in (UUIDS[0], UUIDS[2])),
                       "GPU0 and GPU2 must be idle before their isolated probes")
    scripts = Path(__file__).resolve().parent
    output = switch.RESULTS / "driver615/fork-counter-maintenance"
    output.mkdir(exist_ok=False)
    subprocess.run(["/usr/bin/python3", str(scripts / "verify_arm.py"),
                    "--arm", "patched615", "--passthrough", "--output", str(output / "arm.json")],
                   cwd=switch.ROOT, check=True)
    retained = output / "pstore"
    retained.mkdir()
    records = []
    for source in Path("/sys/fs/pstore").iterdir():
        if source.is_file() and not source.is_symlink():
            target = retained / source.name
            shutil.copyfile(source, target)
            records.append({"name": source.name, "bytes": target.stat().st_size,
                            "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
    evidence = {"collector_uid": os.geteuid(),
                "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "hardware_counter_capture": str(capture), "reused_validated_counter_capture": reused,
                "pstore_records": records,
                "scope": "Retained kernel crash records, copied without clearing them; timestamps must be checked before attributing any record to the SYS interruption",
                "limitation": "An empty pstore does not establish a shutdown cause or rule out a crash"}
    (output / "interruption-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if not reused:
        subprocess.run(["bash", str(scripts / "counters.sh"), "patched615_root"],
                       cwd=switch.ROOT, check=True)
    summarize(capture)
    subprocess.run(["/usr/bin/python3", str(scripts / "summarize_counters.py"), str(capture)],
                   cwd=switch.ROOT, check=True)
    print("Fork counters and retained crash records captured; driver and boot settings are unchanged")


if __name__ == "__main__":
    main()
