"""Read active clock-limit flags during a late, owned CURRENT loop window."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import pynvml

from run import UUIDS
from sample_current import audited, live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    directory = args.run.resolve()
    artifact = Path(json.loads((directory / "inputs.json").read_text())["artifact"])
    owner = json.loads((artifact / "parent_owned_v1.json").read_text())
    preclip = artifact / "candidate/preclip"
    if not live(owner) or not audited(artifact) or list(preclip.glob("preclip-rank*.json")):
        raise RuntimeError("A live, audited accumulation phase is required")
    output = directory / "clock-events-late"
    output.mkdir(exist_ok=False)
    flags = {name: getattr(pynvml, "nvmlClocksEventReason" + name) for name in (
        "GpuIdle", "ApplicationsClocksSetting", "SwPowerCap", "HwSlowdown", "SyncBoost",
        "SwThermalSlowdown", "HwThermalSlowdown", "HwPowerBrakeSlowdown", "DisplayClockSetting")}
    counts = [Counter() for _ in UUIDS]
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "unit": owner["unit"],
               "scope": "Late observation from collector start until the first preclip receipt; not a whole-loop comparison",
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "flag_values": flags, "status": "capture_failed",
               "limitation": "Instantaneous one-second snapshots can miss brief limits; raw unknown bits are retained without interpretation"}
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByUUID(uuid) for uuid in UUIDS]
    deadline = time.monotonic() + 10800
    try:
        with (output / "samples.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_utc", "gpu", "uuid", "clock_events_mask", "temperature_c", "sm_clock_mhz"])
            while live(owner) and not list(preclip.glob("preclip-rank*.json")):
                if time.monotonic() > deadline:
                    raise TimeoutError("Clock-event window exceeded the owned lifetime")
                stamp = datetime.now(timezone.utc).isoformat()
                for gpu, handle in enumerate(handles):
                    mask = pynvml.nvmlDeviceGetCurrentClocksEventReasons(handle)
                    counts[gpu][mask] += 1
                    writer.writerow([stamp, gpu, UUIDS[gpu], mask,
                        pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU),
                        pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)])
                stream.flush()
                time.sleep(1)
        receipt["status"] = "stopped_at_preclip" if list(preclip.glob("preclip-rank*.json")) else "owner_terminal_during_capture"
    finally:
        pynvml.nvmlShutdown()
        receipt["stopped_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["per_gpu"] = [{"gpu": gpu, "uuid": UUIDS[gpu], "samples": sum(values.values()),
            "mask_counts": dict(values), "active_flag_sample_counts": {
                name: sum(count for mask, count in values.items() if mask & bit) for name, bit in flags.items()}}
            for gpu, values in enumerate(counts)]
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Late clock-event observations saved in " + str(output), flush=True)


if __name__ == "__main__":
    main()
