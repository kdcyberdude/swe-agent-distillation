"""Read PCIe path/error snapshots during an owned CURRENT accumulation window."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import pynvml

from pcie_health import error_counts, snapshot
from run import UUIDS
from sample_current import audited, live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    artifact = Path(json.loads((run / "inputs.json").read_text())["artifact"])
    owner = json.loads((artifact / "parent_owned_v1.json").read_text())
    preclip = artifact / "candidate/preclip"
    deadline = time.monotonic() + 10800
    while live(owner) and not audited(artifact):
        if time.monotonic() > deadline:
            raise TimeoutError("No audit before the owned lifetime ended")
        time.sleep(1)
    if not live(owner) or list(preclip.glob("preclip-rank*.json")):
        raise RuntimeError("A live audited accumulation phase is required")
    output = run / "pcie-health"
    output.mkdir(exist_ok=False)
    sources = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in
               (Path(__file__), Path(__file__).with_name("pcie_health.py"))}
    samples = []
    status = "capture_failed"
    pynvml.nvmlInit()
    try:
        print("Observing PCIe path/error counters without creating a CUDA context...", flush=True)
        while live(owner) and not list(preclip.glob("preclip-rank*.json")):
            if time.monotonic() > deadline:
                raise TimeoutError("PCIe health window exceeded the owned lifetime")
            samples.append(snapshot())
            time.sleep(5)
        status = "stopped_at_preclip" if list(preclip.glob("preclip-rank*.json")) else "owner_terminal_during_capture"
    finally:
        pynvml.nvmlShutdown()
        rows = []
        if samples:
            for first in samples[0]["gpus"]:
                observed = [next(gpu for gpu in sample["gpus"] if gpu["uuid"] == first["uuid"]) for sample in samples]
                initial, final = error_counts(first), error_counts(observed[-1])
                rows.append({"gpu": first["index"], "uuid": first["uuid"], "training_gpu": first["uuid"] in UUIDS,
                             "minimum_generation": min(gpu["active_generation"] for gpu in observed),
                             "maximum_generation": max(gpu["active_generation"] for gpu in observed),
                             "minimum_width": min(gpu["active_width"] for gpu in observed),
                             "maximum_width": max(gpu["active_width"] for gpu in observed),
                             "error_counter_deltas": {key: final[key] - value for key, value in initial.items() if key in final}})
        result = {"unit": owner["unit"], "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                  "status": status,
                  "scope": "Observed CURRENT accumulation from collector start until first preclip; GPU6 observed without added load",
                  "source_sha256": sources, "samples": samples, "per_gpu": rows,
                  "limitations": "Five-second software snapshots; shared upstream counters cannot identify one riser. Counter resets can obscure errors; zero deltas do not certify signal integrity"}
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print("PCIe health window saved in " + str(output), flush=True)


if __name__ == "__main__":
    main()
