"""Select raw NVML samples inside measured per-GPU training intervals."""
import csv
from datetime import datetime
import statistics


FIELDS = ["board_power_watts", "gpu_busy_pct", "memory_busy_pct", "vram_used_bytes",
          "sm_clock_mhz", "memory_clock_mhz", "temperature_c", "pcie_generation",
          "pcie_lanes", "pcie_rx_nvml_kb_s", "pcie_tx_nvml_kb_s"]


def measured_samples(path, rank, uuid):
    rows = [r for r in rank["rows"] if not r["warmup"]]
    if not all("started_utc" in r and "ended_utc" in r for r in rows):
        return {"scope": "unavailable: this earlier run has no per-step UTC boundaries",
                "source": str(path), "samples": [], "summary": None}
    intervals = [(datetime.fromisoformat(r["started_utc"]).timestamp(),
                  datetime.fromisoformat(r["ended_utc"]).timestamp()) for r in rows]
    samples = []
    with path.open() as file:
        for row in csv.DictReader(file):
            if row["uuid"] != uuid:
                continue
            timestamp = datetime.fromisoformat(row["utc"]).timestamp()
            if not any(start <= timestamp <= end for start, end in intervals):
                continue
            samples.append({"utc": row["utc"], "elapsed_seconds": timestamp - intervals[0][0],
                            **{key: float(row[key]) if row[key] else None for key in FIELDS}})
    summary = {}
    for key in FIELDS:
        values = [r[key] for r in samples if r[key] is not None]
        summary[key] = {"sample_count": len(values), "mean": statistics.mean(values) if values else None,
                        "min": min(values) if values else None, "max": max(values) if values else None}
    return {"scope": "200 ms sampling, measured step intervals only; setup and warmup excluded",
            "interpretation": "NVML busy percentages are activity, not FLOPs or bandwidth utilization. PCIe KB/s values are short NVML samples, not integrated payload bytes.",
            "source": str(path), "intervals_utc": [{"start": r["started_utc"], "end": r["ended_utc"]} for r in rows],
            "samples": samples, "summary": summary}
