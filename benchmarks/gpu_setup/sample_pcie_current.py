"""Sample driver-reported PCIe traffic during an owned CURRENT phase."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time

import pynvml

from sample_current import audited, live
from run import UUIDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    directory = args.run.resolve()
    inputs = json.loads((directory / "inputs.json").read_text())
    artifact = Path(inputs["artifact"])
    owner = json.loads((artifact / "parent_owned_v1.json").read_text())
    preclip = artifact / "candidate/preclip"
    deadline = time.monotonic() + 10800
    while live(owner) and not audited(artifact):
        if time.monotonic() > deadline:
            raise TimeoutError("No audit marker before the original owned lifetime ended")
        time.sleep(1)
    if not live(owner) or list(preclip.glob("preclip-rank*.json")):
        raise RuntimeError("An owned, audited CURRENT accumulation phase is required")
    output = directory / "pcie-metrics"
    output.mkdir(exist_ok=False)
    pynvml.nvmlInit()
    handles = [pynvml.nvmlDeviceGetHandleByUUID(uuid) for uuid in UUIDS]
    values = [[[], []] for _ in UUIDS]
    receipt = {"unit": owner["unit"], "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
               "started_utc": datetime.now(timezone.utc).isoformat(), "target_frequency_hz": 10,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "scope": "Observed accumulation phase from collector start until the first preclip receipt; GPU5 includes desktop activity",
               "units": "Driver-reported KB/s, as documented by NVIDIA NVML",
               "limitation": "Each query covers a 20 ms counter window; queries are sequential and can reduce the achieved sampling rate. This is not an integrated byte count or exact whole-loop average",
               "api_reference": "https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html"}
    start = time.monotonic()
    print("Sampling PCIe traffic on the six training GPUs...", flush=True)
    try:
        with (output / "samples.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(["monotonic_seconds", "gpu", "uuid", "rx_kb_s", "tx_kb_s"])
            while live(owner) and not list(preclip.glob("preclip-rank*.json")):
                beginning = time.monotonic()
                if beginning > deadline:
                    raise TimeoutError("Counter window exceeded the original owned lifetime")
                for rank, handle in enumerate(handles):
                    rx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_RX_BYTES)
                    tx = pynvml.nvmlDeviceGetPcieThroughput(handle, pynvml.NVML_PCIE_UTIL_TX_BYTES)
                    writer.writerow([time.monotonic(), rank, UUIDS[rank], rx, tx])
                    values[rank][0].append(rx)
                    values[rank][1].append(tx)
                stream.flush()
                time.sleep(max(0, 0.1 - (time.monotonic() - beginning)))
        receipt["status"] = "stopped_at_preclip" if live(owner) else "owner_terminal_during_capture"
    finally:
        pynvml.nvmlShutdown()
        receipt["stopped_utc"] = datetime.now(timezone.utc).isoformat()
        receipt["elapsed_seconds"] = time.monotonic() - start
        receipt["per_gpu"] = [{"gpu": rank, "uuid": UUIDS[rank], "samples": len(rx),
                               "achieved_sample_frequency_hz": len(rx) / receipt["elapsed_seconds"],
                               "mean_rx_kb_s": statistics.mean(rx) if rx else None,
                               "mean_tx_kb_s": statistics.mean(tx) if tx else None}
                              for rank, (rx, tx) in enumerate(values)]
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("PCIe samples saved in " + str(output), flush=True)


if __name__ == "__main__":
    main()
