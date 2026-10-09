"""Clip Nsight device samples to real timed SFT steps using export epoch metadata."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics

NAMES = {
    "sm_active_pct": "SMs Active [Throughput %]",
    "tensor_active_pct": "Tensor Active [Throughput %]",
    "dram_read_pct": "DRAM Read Bandwidth [Throughput %]",
    "dram_write_pct": "DRAM Write Bandwidth [Throughput %]",
    "pcie_rx_pct": "PCIe RX Throughput [Throughput %]",
    "pcie_tx_pct": "PCIe TX Throughput [Throughput %]",
}


def timed_counters(run):
    run = Path(run)
    paths = sorted(run.glob("hardware-metrics*/summary.json"))
    if not paths:
        return None
    result = json.loads((run / "result.json").read_text())
    if not all("started_utc" in row and "ended_utc" in row
               for rank in result["per_rank"] for row in rank["rows"][1:]):
        return None
    capture = json.loads(paths[-1].read_text())
    rows, exports = [], []
    for group, export in capture["exports"].items():
        path = Path(export["path"])
        exports.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        with sqlite3.connect("file:" + str(path) + "?mode=ro", uri=True) as db:
            epochs = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchall()
            if len(epochs) != 1:
                raise ValueError("Expected one session epoch for timestamp conversion")
            epoch = epochs[0][0]
            inventory = {("GPU-" + uuid if not uuid.startswith("GPU-") else uuid): gpu
                         for gpu, uuid in db.execute("SELECT id,uuid FROM TARGET_INFO_GPU")}
            for rank, uuid in zip(result["per_rank"], result["uuids"]):
                if uuid not in inventory:
                    continue
                gpu = inventory[uuid]
                if str(gpu) not in capture["receipt"]["groups"][group]:
                    continue
                definitions = {name: (type_id, metric_id) for type_id, metric_id, name in db.execute(
                    "SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS") if type_id & 0xFF == gpu}
                intervals = [(int(datetime.fromisoformat(row["started_utc"]).timestamp() * 1e9) - epoch,
                              int(datetime.fromisoformat(row["ended_utc"]).timestamp() * 1e9) - epoch)
                             for row in rank["rows"][1:]]
                metrics = {}
                for key, name in NAMES.items():
                    if name not in definitions:
                        metrics[key] = None
                        continue
                    type_id, metric_id = definitions[name]
                    samples, spans = [], []
                    for start, end in intervals:
                        selected = db.execute("SELECT timestamp,value FROM GPU_METRICS WHERE typeId=? AND metricId=? "
                                              "AND timestamp BETWEEN ? AND ? ORDER BY timestamp",
                                              (type_id, metric_id, start, end)).fetchall()
                        samples.extend(selected)
                        spans.append({"samples": len(selected), "duration_seconds": (end - start) / 1e9,
                                      "first_offset_seconds": (selected[0][0] - start) / 1e9 if selected else None,
                                      "last_offset_seconds": (end - selected[-1][0]) / 1e9 if selected else None,
                                      "max_sample_gap_seconds": max((b[0] - a[0]) / 1e9 for a, b in zip(selected, selected[1:]))
                                      if len(selected) > 1 else None})
                    values = [v for _, v in samples]
                    metrics[key] = {"mean": statistics.mean(values) if values else None,
                                    "min": min(values) if values else None, "max": max(values) if values else None,
                                    "samples": len(values), "per_step_sampling": spans}
                rows.append({"uuid": uuid, "physical_gpu": gpu, "metrics": metrics})
    if len(rows) != result["world_size"]:
        raise ValueError("Export inventory does not cover selected GPUs")
    return {"scope": "Sample means restricted to each GPU's measured step UTC boundaries; setup/warmup excluded",
            "timestamp_conversion": "absolute sample UTC ns = TARGET_INFO_SESSION_START_TIME.utcEpochNs + GPU_METRICS.timestamp",
            "definitions": "DRAM interface-active cycles are not GB/s. PCIe percentages count protocol bytes versus negotiated path capacity. Tensor activity is not MFU.",
            "sampling": "100 Hz requested; integer percentages; retained boundary offsets and maximum gaps",
            "source": str(paths[-1]), "exports": exports, "per_gpu": sorted(rows, key=lambda row: row["physical_gpu"])}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = timed_counters(args.run)
    if report is None:
        raise ValueError("No counter export with timed-step boundaries")
    path = args.run / "timed-counter-summary.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)
